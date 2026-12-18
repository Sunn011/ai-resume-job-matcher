# AI Resume & Job Matcher — Complete Code Documentation

This document explains every module, class, function, data contract, script, test, and configuration file in `resume-job-matcher`.

---

## 1. End-to-End Data Flow

```text
PDF / TXT / Raw Text
   │
   ▼
src/parser.py  ──► ParsedDocument (raw_text, clean_text, lemmatized_text,
   │                               skills, years_experience, education_level,
   │                               sections, emails, urls, page_count)
   ├──► src/skills.py      ──► SkillGapResult (matched, missing, extra, overlap_pct)
   ├──► src/embeddings.py  ──► SemanticMatcher (all-MiniLM-L6-v2 cosine & section sims)
   ├──► src/features.py    ──► 9-feature vector (FEATURE_COLUMNS)
   └──► src/model.py       ──► ResumeJobPipeline.score() / score(resume, jd)
                                 ├── Job Category Classifier (TF-IDF + LogReg/SVM/RF)
                                 ├── Match Score Regressor (XGBoost / Random Forest)
                                 └── MatchResult
                                       │
                                       ▼
                               src/feedback.py ──► FeedbackResult (Anthropic / OpenAI / Local Fallback)
                                       │
                                       ▼
                               app/app.py (Streamlit Dashboard)
```

---

## 2. Package Exports (`src/__init__.py`)

Re-exports the primary parsing and skill-extraction APIs:
- `ParsedDocument`, `clean_text`, `extract_text_from_pdf`, `parse_resume` (from `src.parser`)
- `SkillGapResult`, `compare_skills`, `extract_entities`, `extract_skills` (from `src.skills`)

---

## 3. Resume & JD Parser (`src/parser.py`)

Handles PDF/text ingestion, PII removal, normalization, lemmatization, and metadata extraction.

### Constants & Patterns
- `STOPWORDS`: Frozen set of common English stopwords used when the full `spaCy` model is not installed.
- `URL_RE`, `EMAIL_RE`, `PHONE_RE`: Regex patterns for extracting/stripping PII and links.
- `EXPLICIT_YEARS_RE`: Matches phrases such as `"5+ years"`, `"3 yrs of experience"`.
- `DATE_RANGE_RE`: Matches work history ranges like `"2019 - 2024"` or `"2022 - Present"`.
- `EDUCATION_PATTERNS`: Ranked degree patterns (`4`: PhD/Doctorate, `3`: Master's, `2`: Bachelor's, `1`: Associate/Diploma).
- `SECTION_HEADERS`: Line-level regexes for `summary`, `skills`, `experience`, `projects`, and `education`.

### Dataclass: `ParsedDocument` (`src/parser.py#L98`)
| Field | Type | Description |
| --- | --- | --- |
| `raw_text` | `str` | Unmodified extracted text |
| `clean_text` | `str` | Lowercased text with URLs/emails/phones stripped while keeping `+#./-` for tokens like `c++`, `c#`, `.net`, `ci/cd` |
| `lemmatized_text` | `str` | Stopword-filtered, lemmatized tokens joined by space |
| `skills` | `list[str]` | Canonical skills extracted via `src.skills.extract_skills` |
| `years_experience` | `float` | Max of explicit year mentions and non-overlapping merged date-range durations (capped at `40.0`) |
| `education_level` | `int` | Highest matched degree rank (`0`–`4`) |
| `education_labels` | `list[str]` | Human-readable matched degree labels |
| `emails`, `urls` | `list[str]` | Extracted contact artifacts |
| `sections` | `dict[str, str]` | Heuristic section dictionary (`general`, `summary`, `skills`, `experience`, `projects`, `education`) |
| `page_count` | `int` | Number of PDF pages (`1` for plain text) |

### Functions
- `extract_text_from_pdf(pdf_source) -> tuple[str, int]` (`src/parser.py#L114`): Reads from file path, `bytes`, or binary stream using `pdfplumber` with automatic fallback to `pypdf`.
- `clean_text(text: str) -> str` (`src/parser.py#L155`): Strips URLs/emails/phones, lowercases, preserves technical punctuation (`+#./-`), and collapses whitespace.
- `lemmatize_and_remove_stopwords(text: str) -> str` (`src/parser.py#L187`): Uses `spacy` (`en_core_web_sm` if installed) or `_simple_lemmatize()` + `STOPWORDS`.
- `extract_years_experience(text: str) -> float` (`src/parser.py#L210`): Merges overlapping date intervals so concurrent roles are not double-counted.
- `extract_education(text: str) -> tuple[int, list[str]]` (`src/parser.py#L242`): Detects degree levels and returns `(highest_rank, labels)`.
- `split_sections(text: str) -> dict[str, str]` (`src/parser.py#L255`): Splits document lines into logical sections.
- `parse_resume(source, is_pdf=None) -> ParsedDocument` (`src/parser.py#L280`): Unified entry point accepting a PDF path, raw `.pdf` bytes, file-like stream, `.txt` path, or raw string.

---

## 4. Skill Extraction & Gap Analysis (`src/skills.py`)

### Taxonomy: `SKILL_TAXONOMY`
Dictionary mapping canonical lowercase skill names (e.g., `"scikit-learn"`, `"kubernetes"`, `"sentence-transformers"`, `"postgresql"`, `"c++"`) to alias lists (e.g., `["sklearn", "scikit learn"]`).

### Dataclass: `SkillGapResult` (`src/skills.py#L181`)
- `resume_skills`, `jd_skills`, `matched_skills`, `missing_skills`, `extra_skills` (`list[str]`)
- `overlap_pct` (`float`, `0.0`–`100.0`)

### Functions
- `_compile_skill_patterns()` (`src/skills.py#L129`): Compiles boundary-aware regexes `(?<![a-z0-9])(...)(?![a-z0-9])` sorted longest-alias-first so tokens like `c++`, `c#`, `.net`, and `ci/cd` match reliably.
- `_get_entity_ruler_nlp()` (`src/skills.py#L144`): Builds a `spacy.blank("en")` pipeline with an `EntityRuler` tagging `SKILL` entities with canonical `ent_id`.
- `extract_skills(text: str) -> list[str]` (`src/skills.py#L192`): Combines regex pattern matching and `spaCy` `EntityRuler` entities into a sorted deduplicated list.
- `extract_entities(text: str) -> dict[str, object]` (`src/skills.py#L214`): Returns `skills`, `years_experience`, `education_level`, and `education_labels`.
- `compare_skills(resume_skills, jd_skills) -> SkillGapResult` (`src/skills.py#L227`): Performs set intersection/difference and computes `overlap_pct = 100.0 * len(matched) / len(jd_set)`.

---

## 5. Semantic Embeddings (`src/embeddings.py`)

- `DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"`
- `get_embedding_model(model_name)` (`src/embeddings.py#L18`): Loads `SentenceTransformer` once per process (`_MODEL_CACHE`), trying `local_files_only=True` first to avoid offline retry delays, then falling back to Hub download if not cached locally.

### Class: `SemanticMatcher` (`src/embeddings.py#L33`)
- `encode(texts, batch_size=32) -> np.ndarray` (`src/embeddings.py#L67`): Returns L2-normalized dense embeddings (`384`-dim for `all-MiniLM-L6-v2`). If `allow_fallback=True` and weights are unreachable offline, falls back to L2-normalized character n-gram TF-IDF vectors and sets `backend_name = "fallback:char_tfidf"`.
- `similarity(text_a, text_b) -> float` (`src/embeddings.py#L88`): Dot product of normalized embeddings clipped to `[0.0, 1.0]`.
- `batch_pair_similarity(resumes, jds, batch_size=32) -> np.ndarray` (`src/embeddings.py#L96`): Vectorized pairwise cosine similarity across aligned lists.
- `section_similarities(sections, jd_text) -> dict[str, float]` (`src/embeddings.py#L119`): Computes semantic alignment per resume section (only sections longer than 20 characters).

---

## 6. Feature Engineering (`src/features.py`)

### Feature Schema: `FEATURE_COLUMNS`
1. `embedding_similarity` — Sentence-BERT cosine similarity (`0.0`–`1.0`)
2. `tfidf_similarity` — TF-IDF bigram cosine similarity (`0.0`–`1.0`)
3. `skill_overlap_ratio` — `overlap_pct / 100.0`
4. `matched_skills_count` — Count of overlapping skills
5. `missing_skills_count` — Count of required JD skills absent from resume
6. `jd_skills_count` — Total canonical skills detected in JD
7. `experience_gap` — `resume_years - jd_required_years` (clipped to `[-10.0, 15.0]`)
8. `education_match` — `1.0` if `resume_edu >= jd_edu` (or `0.75` if neither mentions a degree), `0.5` if 1 level below, `0.0` otherwise
9. `length_ratio` — `log1p(resume_words) / log1p(max(jd_words, 20))` clipped to `[0.2, 2.0]`

### Functions
- `compute_tfidf_similarity(text_a, text_b, vectorizer=None) -> float` (`src/features.py#L30`)
- `compute_education_match(resume_edu, jd_edu) -> float` (`src/features.py#L50`)
- `build_pair_features(resume_doc, jd_doc, ...) -> tuple[dict[str, float], SkillGapResult]` (`src/features.py#L61`)
- `build_feature_matrix(pairs_df, matcher=None, tfidf_vectorizer=None) -> pd.DataFrame` (`src/features.py#L107`): Batch-computes all 9 features across a DataFrame of resume-JD pairs.

---

## 7. ML Training & Inference (`src/model.py`)

### Dataclass: `MatchResult` (`src/model.py#L39`)
Contains `match_score`, `fit_band` (`Strong Fit` >=80, `Good Fit` >=60, `Moderate Fit` >=40, `Low Fit` <40), `predicted_category`, `category_confidence`, `top_categories`, `embedding_similarity`, `tfidf_similarity`, `skill_overlap_pct`, `matched_skills`, `missing_skills`, `extra_skills`, `resume_years_experience`, `jd_required_years`, `experience_gap`, `education_match`, `features`, `section_similarities`, `embedding_backend`, `scorer_backend`, `resume_doc`, and `jd_doc`.

### Training Function: `train_pipeline(resumes_csv, pairs_csv, models_dir, random_state=42)` (`src/model.py#L75`)
1. Parses resumes and fits `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000, sublinear_tf=True)`.
2. Splits resumes 80/20 stratified and trains **Logistic Regression**, **Linear SVM (`LinearSVC`)**, and **Random Forest Classifier**, recording accuracy, weighted precision/recall/F1, and confusion matrix.
3. Builds the 9-feature matrix for `pairs_csv` and records mean same-role vs. cross-role similarity for TF-IDF vs. Sentence-BERT.
4. Splits pairs 80/20 and trains **XGBoost Regressor** (`n_estimators=250`, `max_depth=4`, `learning_rate=0.06`) and **Random Forest Regressor** (`n_estimators=250`, `max_depth=8`), selecting the lowest-RMSE model and logging XGBoost feature importances.
5. Saves `tfidf_vectorizer.joblib`, `job_classifier.joblib`, `match_scorer.joblib`, and `metrics_summary.json` into `models/`.

### Inference Class & Function
- `ResumeJobPipeline(models_dir=DEFAULT_MODELS_DIR)` (`src/model.py#L260`): Loads saved artifacts (falling back to a deterministic weighted formula if artifacts are missing).
  - `predict_category(doc) -> tuple[str, float, list[tuple[str, float]]]` (`src/model.py#L287`)
  - `score(resume, jd) -> MatchResult` (`src/model.py#L313`)
- `score(resume, jd, models_dir=DEFAULT_MODELS_DIR) -> MatchResult` (`src/model.py#L377`): Module-level singleton wrapper matching the Phase 5 specification.

---

## 8. Generative AI Feedback (`src/feedback.py`)

### Dataclass: `FeedbackResult` (`src/feedback.py#L19`)
- `top_improvements` (`list[str]`, up to 5 items)
- `rewritten_summary` (`str`)
- `suggested_keywords` (`list[str]`, up to 12 items)
- `provider` (`"anthropic"`, `"openai"`, or `"local_heuristic"`)
- `note` (`str`)

### Functions
- `generate_feedback(..., provider=None, api_key=None) -> FeedbackResult` (`src/feedback.py#L189`):
  - Resolves `LLM_PROVIDER` (`auto`, `anthropic`, `openai`, or anything else for local fallback) and reads `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` from environment variables (or optional per-session UI key).
  - Truncates inputs to `MAX_INPUT_CHARS = 6000` (`_truncate`), builds a strict JSON prompt (`_build_prompt`), calls Anthropic (`_call_anthropic`) or OpenAI (`_call_openai`), and parses JSON even inside markdown code fences (`_parse_json_response`).
  - Automatically degrades to `_heuristic_feedback` if no key is present or if an API call raises an error.

---

## 9. Dataset & Sample PDF Generator (`src/data_prep.py`)

- `ROLE_PROFILES`: Skill, title, degree, and bullet templates for 8 roles (`Data Scientist`, `Machine Learning Engineer`, `Backend Engineer`, `Frontend Developer`, `Data Analyst`, `DevOps & Cloud Engineer`, `Product Manager`, `Cybersecurity Analyst`).
- `generate_resume_record`, `generate_jd_record`, `_compute_synthetic_fit_label`: Synthesizes realistic resumes (with cross-domain skill mixing and varied titles), job descriptions, and 0–100 fit labels.
- `_write_simple_pdf(text, output_path)` (`src/data_prep.py#L235`): Pure-Python PDF 1.4 writer generating selectable-text PDFs with Helvetica Type1 font.
- `prepare_datasets(...) -> dict[str, Path]` (`src/data_prep.py#L277`): Writes `data/raw/resumes.csv`, `data/raw/job_descriptions.csv`, `data/processed/resume_job_pairs.csv`, 10 sample PDFs (`data/samples/sample_*.pdf`), `sample_resumes.json`, and `sample_jds.json`.

---

## 10. Scripts, Notebook, Web App & Tests

- **`scripts/train_and_evaluate.py`**:
  - `generate_eda_and_eval_plots(...)` (`scripts/train_and_evaluate.py#L26`): Generates 7 matplotlib/seaborn PNGs (`01_category_distribution.png` through `07_xgboost_feature_importance.png`) in `reports/figures/`.
  - `verify_sample_pdfs(samples_dir, pipeline)` (`scripts/train_and_evaluate.py#L165`): Parses and scores all 10 sample PDFs.
  - `main()` (`scripts/train_and_evaluate.py#L192`): Runs dataset creation -> model training -> plot generation -> PDF verification.
- **`app/app.py`**:
  - `load_pipeline()` (`app/app.py#L72`): `@st.cache_resource` wrapper loading `ResumeJobPipeline`.
  - `load_samples()` (`app/app.py#L77`): Loads 1-click demo resumes and JDs for the sidebar.
  - `render_pills()` (`app/app.py#L87`): Renders color-coded HTML pills for matched, missing, and extra skills.
  - `build_markdown_report(result, feedback)` (`app/app.py#L95`): Builds a downloadable `.md` match report.
  - `main()` (`app/app.py#L124`): Renders the sidebar configuration and two main tabs (`Resume & JD Matcher` and `Model Benchmarks & EDA`).
- **`notebooks/eda_and_experiments.ipynb`**: Interactive notebook covering EDA (5+ plots), TF-IDF baselines, SBERT comparison, and XGBoost feature importance.
- **`tests/test_pipeline.py`**: `pytest` suite (`test_clean_text_removes_pii_and_keeps_tech_tokens`, `test_skill_extraction_and_gap`, `test_parse_all_10_sample_pdfs`, `test_score_pipeline_and_feedback`).

---

## 11. Configuration & Deployment Files

- **`requirements.txt`**: Python dependencies (including `pillow>=10.0.0,<13.0.0` for Streamlit compatibility).
- **`pyproject.toml`**: `pytest` configuration (`pythonpath = ["."]`, `testpaths = ["tests"]`).
- **`.streamlit/config.toml`**: Headless server and Indigo theme colors.
- **`Dockerfile`**: `python:3.11-slim` container running Streamlit on port `7860` (Hugging Face Spaces compatible).
- **`.env.example`**: Template for `LLM_PROVIDER`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`.
- **`README.md`**: Contains Hugging Face Spaces YAML frontmatter (`sdk: streamlit`, `app_file: app/app.py`), architecture diagram, verified experiment tables, setup guide, and resume bullets.
