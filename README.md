---
title: AI Resume & Job Matcher
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: 1.54.0
app_file: app/app.py
pinned: false
---

# AI Resume & Job Matcher

An end-to-end **Machine Learning, Deep Learning, and Generative AI** web application that parses PDF/TXT resumes, extracts skills and experience, classifies target job categories, computes a hybrid **Sentence-BERT + XGBoost/Random Forest** match score, and generates structured resume improvement feedback.

## Problem Statement

Job seekers often struggle to tell why a strong resume gets filtered out by Applicant Tracking Systems (ATS) or misses key role expectations. Keyword-only checkers miss semantic equivalents (e.g., *"built transformer ranking models"* vs. *"deep learning NLP"*), while generic LLM prompts provide no quantitative skill-gap or scoring signal. This project combines classical NLP, dense transformer embeddings, gradient-boosted tabular scoring, and LLM coaching into one interpretable pipeline.

## System Architecture

```mermaid
flowchart LR
    A["Resume PDF / Text"] --> B["src/parser.py (pdfplumber + regex + spaCy)"]
    C["Job Description"] --> D["src/skills.py (Taxonomy + EntityRuler)"]
    B --> D
    B --> E["src/embeddings.py (Sentence-BERT all-MiniLM-L6-v2)"]
    C --> E
    B --> F["TF-IDF Job Classifier (LogReg / SVM / RF)"]
    D --> G["src/features.py (Feature Engineering)"]
    E --> G
    B --> G
    G --> H["src/model.py (XGBoost / Random Forest Scorer)"]
    H --> I["src/feedback.py (Anthropic / OpenAI / Local Fallback)"]
    I --> J["app/app.py (Streamlit Dashboard)"]
```

## Project Structure

```text
resume-job-matcher/
|-- app/
|   `-- app.py                  # Streamlit interactive web application
|-- data/
|   |-- raw/                    # resumes.csv (440), job_descriptions.csv (160)
|   |-- processed/              # resume_job_pairs.csv (960 labeled pairs)
|   `-- samples/                # 10 sample PDF resumes + sample_jds.json
|-- models/                     # Trained TF-IDF, classifier, scorer & metrics_summary.json
|-- notebooks/
|   `-- eda_and_experiments.ipynb
|-- reports/
|   `-- figures/                # 7 EDA & evaluation charts
|-- scripts/
|   `-- train_and_evaluate.py   # Reproducible training, evaluation & plot script
|-- src/
|   |-- parser.py               # PDF extraction, PII stripping, lemmatization, experience/education
|   |-- skills.py               # 100+ skill taxonomy, EntityRuler NER, skill-gap comparison
|   |-- embeddings.py           # Sentence-BERT (all-MiniLM-L6-v2) similarity & section matching
|   |-- features.py             # Hybrid ML + DL feature matrix builder
|   |-- model.py                # Classifier + XGBoost/RF scorer + score(resume, jd) API
|   |-- feedback.py             # Anthropic / OpenAI / deterministic heuristic feedback
|   `-- data_prep.py            # Synthetic multi-role benchmark & PDF sample generator
|-- tests/
|   `-- test_pipeline.py        # Automated pytest verification suite
|-- .streamlit/config.toml
|-- Dockerfile
|-- requirements.txt
`-- .env.example
```

## Dataset & Label Methodology

- **Corpus:** 440 synthetic multi-role resumes across **8 technical & product categories** (`Data Scientist`, `Machine Learning Engineer`, `Backend Engineer`, `Frontend Developer`, `Data Analyst`, `DevOps & Cloud Engineer`, `Product Manager`, `Cybersecurity Analyst`), 160 job descriptions, and **960 balanced same-role / cross-role pairs**.
- **Fit Score Labels (0–100):** Derived from a weighted combination of skill overlap (48%), role alignment (34%), and experience adequacy (18%) with Gaussian noise (`sigma = 2.5`) to benchmark regression models. *(Limit: synthetic labels capture structured skill/role fit well, whereas real hiring outcomes also depend on project depth and interview signals; real Kaggle datasets such as Resume Dataset & LinkedIn Job Postings can be dropped into `data/raw/` to extend training.)*

## Experimental Results

### 1. Job Category Classification (80/20 Stratified Split, 8 Categories)

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Linear SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 2. TF-IDF Baseline vs. Sentence-BERT (`all-MiniLM-L6-v2`)

| Similarity Method | Same-Role Mean | Cross-Role Mean | Separation Gap |
| --- | ---: | ---: | ---: |
| TF-IDF Cosine Baseline | 0.1823 | 0.0340 | 0.1483 |
| Sentence-BERT (`all-MiniLM-L6-v2`) | 0.5197 | 0.3911 | 0.1286 |

*Why combine both?* TF-IDF provides sharp lexical separation on exact role keywords, while Sentence-BERT captures semantic paraphrases and yields higher dense similarity (`0.5197` vs `0.1823`) when candidates express skills using different phrasing.

### 3. Hybrid Match Score Regression (9 Engineered Features)

| Model | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Random Forest Regressor | 7.9786 | 5.4607 | 0.9327 |
| XGBoost Regressor | 8.0906 | 5.6318 | 0.9308 |

Top XGBoost feature importances: `skill_overlap_ratio` (0.4134), `missing_skills_count` (0.4117), `tfidf_similarity` (0.1346), `matched_skills_count` (0.0143), `experience_gap` (0.0089).

### Key Visualizations

| Category Distribution | TF-IDF vs. Sentence-BERT | XGBoost Feature Importance |
| --- | --- | --- |
| ![Category Distribution](reports/figures/01_category_distribution.png) | ![TF-IDF vs SBERT](reports/figures/06_tfidf_vs_sbert.png) | ![Feature Importance](reports/figures/07_xgboost_feature_importance.png) |

## Local Setup & Usage

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows: venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure LLM API key for Gen AI feedback
cp .env.example .env
# Edit .env and add ANTHROPIC_API_KEY or OPENAI_API_KEY

# 4. Generate dataset, train models, and build evaluation plots
python scripts/train_and_evaluate.py

# 5. Run automated tests
pytest -v

# 6. Launch Streamlit app
streamlit run app/app.py
```

## Cloud Deployment

This repository is pre-configured for one-step deployment on:
1. **Hugging Face Spaces (Streamlit or Docker):** Includes the required `README.md` YAML metadata (`sdk: streamlit`, `app_file: app/app.py`) and a `Dockerfile` exposing port `7860`. Push this repo to a Hugging Face Space to go live.
2. **Streamlit Community Cloud:** Push this repo to GitHub and point Streamlit Community Cloud to `app/app.py`. Add `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in Secrets (optional; built-in heuristic feedback works without a key).

## Resume Bullets (Verified Metrics)

- Built an **AI Resume & Job Matcher** combining **Sentence-BERT (`all-MiniLM-L6-v2`)**, **TF-IDF classification**, and **XGBoost/Random Forest** scoring on 440 resumes and 960 labeled pairs across 8 job categories, achieving **0.9327 R² (5.46 MAE)** on fit-score prediction and **100% F1** on role classification.
- Engineered an NLP resume parser (`pdfplumber`, regex, `spaCy`) extracting canonical skills, experience years, education, and section-level semantic alignment with automated skill-gap analysis across 10+ test PDFs.
- Integrated a multi-provider Generative AI coaching module (Anthropic Claude / OpenAI with deterministic fallback) into an interactive **Streamlit** application packaged with **Docker** and **Hugging Face Spaces** support.
