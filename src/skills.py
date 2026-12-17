"""Skill extraction, entity recognition, and skill-gap analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from src.parser import extract_education, extract_years_experience

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None


# Canonical skill name -> list of aliases/synonyms (all matched case-insensitively)
SKILL_TAXONOMY: dict[str, list[str]] = {
    # Programming Languages
    "python": ["python", "py"],
    "java": ["java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp"],
    "go": ["golang", "go language"],
    "rust": ["rust"],
    "scala": ["scala"],
    "r": ["r programming", "rstudio"],
    "sql": ["sql", "t-sql", "pl/sql"],
    "bash": ["bash", "shell scripting", "linux shell"],
    # ML / DL / AI
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl", "neural networks"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "cv", "image processing"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf", "keras"],
    "xgboost": ["xgboost", "gradient boosting"],
    "lightgbm": ["lightgbm"],
    "sentence-transformers": ["sentence-transformers", "sentence-bert", "sbert"],
    "hugging face": ["hugging face", "huggingface", "transformers"],
    "spacy": ["spacy"],
    "nltk": ["nltk"],
    "bert": ["bert", "roberta", "distilbert"],
    "llm": ["llm", "llms", "large language models", "generative ai", "genai"],
    "rag": ["rag", "retrieval augmented generation"],
    "prompt engineering": ["prompt engineering"],
    "langchain": ["langchain", "langgraph"],
    "openai api": ["openai", "openai api", "gpt-4", "gpt"],
    "anthropic api": ["anthropic", "claude api", "claude"],
    "feature engineering": ["feature engineering"],
    "a/b testing": ["a/b testing", "ab testing", "experimentation"],
    "mlops": ["mlops", "ml ops", "model deployment"],
    "mlflow": ["mlflow"],
    "faiss": ["faiss", "vector database", "vector db", "pinecone", "chromadb"],
    # Data Engineering & Analytics
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scipy": ["scipy"],
    "matplotlib": ["matplotlib"],
    "seaborn": ["seaborn"],
    "plotly": ["plotly"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "excel": ["excel", "microsoft excel"],
    "pyspark": ["pyspark", "apache spark", "spark"],
    "hadoop": ["hadoop"],
    "kafka": ["kafka", "apache kafka"],
    "airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt"],
    "etl": ["etl", "elt", "data pipelines"],
    "snowflake": ["snowflake"],
    "bigquery": ["bigquery"],
    # Databases
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch", "elastic search"],
    "sqlite": ["sqlite"],
    # Backend & APIs
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django"],
    "node.js": ["node.js", "nodejs", "node js"],
    "express": ["express.js", "expressjs"],
    "spring boot": ["spring boot", "spring"],
    ".net": [".net", "asp.net"],
    "rest api": ["rest api", "restful", "rest apis"],
    "graphql": ["graphql"],
    "microservices": ["microservices"],
    # Frontend
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "vue.js": ["vue", "vue.js", "vuejs"],
    "angular": ["angular"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "tailwind css": ["tailwind", "tailwind css", "tailwindcss"],
    "streamlit": ["streamlit"],
    "gradio": ["gradio"],
    # Cloud, DevOps & Infra
    "aws": ["aws", "amazon web services", "s3", "ec2", "lambda", "sagemaker"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform", "iac"],
    "ci/cd": ["ci/cd", "github actions", "jenkins", "gitlab ci"],
    "git": ["git", "github", "gitlab"],
    "linux": ["linux", "ubuntu"],
    "nginx": ["nginx"],
    # Security & Testing
    "pytest": ["pytest", "unit testing", "tdd"],
    "selenium": ["selenium", "playwright"],
    "oauth": ["oauth", "jwt", "sso"],
    "cybersecurity": ["cybersecurity", "network security", "penetration testing", "owasp"],
    "siem": ["siem", "splunk", "soc"],
    # Product & Agile
    "product management": ["product management", "product roadmap", "product strategy"],
    "agile": ["agile", "scrum", "kanban", "jira"],
    "sql analytics": ["data analysis", "data analytics", "kpi", "metrics"],
    "pdfplumber": ["pdfplumber", "pymupdf"],
}


def _compile_skill_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Compile boundary-aware regex patterns for every canonical skill."""
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for canonical, aliases in SKILL_TAXONOMY.items():
        escaped = [re.escape(alias) for alias in sorted(aliases, key=len, reverse=True)]
        # Use non-word boundaries so terms like c++, c#, .net, ci/cd match accurately
        pattern_str = r"(?<![a-z0-9])(?:" + "|".join(escaped) + r")(?![a-z0-9])"
        compiled.append((canonical, re.compile(pattern_str, re.IGNORECASE)))
    return compiled


_SKILL_PATTERNS = _compile_skill_patterns()
_ENTITY_RULER_NLP = None


def _get_entity_ruler_nlp():
    """Build a lightweight spaCy EntityRuler pipeline for skill recognition."""
    global _ENTITY_RULER_NLP
    if _ENTITY_RULER_NLP is not None:
        return _ENTITY_RULER_NLP
    if spacy is None:
        return None
    try:
        nlp = spacy.blank("en")
        ruler = nlp.add_pipe("entity_ruler")
        patterns = []
        for canonical, aliases in SKILL_TAXONOMY.items():
            for alias in aliases:
                if " " in alias:
                    patterns.append(
                        {
                            "label": "SKILL",
                            "pattern": [{"LOWER": tok} for tok in alias.lower().split()],
                            "id": canonical,
                        }
                    )
                else:
                    patterns.append(
                        {
                            "label": "SKILL",
                            "pattern": [{"LOWER": alias.lower()}],
                            "id": canonical,
                        }
                    )
        ruler.add_patterns(patterns)
        _ENTITY_RULER_NLP = nlp
        return _ENTITY_RULER_NLP
    except Exception:
        return None


@dataclass
class SkillGapResult:
    """Comparison of resume skills against job description skills."""

    resume_skills: list[str]
    jd_skills: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]
    overlap_pct: float


def extract_skills(text: str) -> list[str]:
    """Extract canonical skills from text using taxonomy regex + spaCy EntityRuler."""
    if not text:
        return []

    found: set[str] = set()
    lower_text = text.lower()

    for canonical, pattern in _SKILL_PATTERNS:
        if pattern.search(lower_text):
            found.add(canonical)

    nlp = _get_entity_ruler_nlp()
    if nlp is not None:
        doc = nlp(lower_text[:100000])
        for ent in doc.ents:
            if ent.label_ == "SKILL" and ent.ent_id_:
                found.add(ent.ent_id_)

    return sorted(found)


def extract_entities(text: str) -> dict[str, object]:
    """Extract skills, education, and experience entities from text."""
    skills = extract_skills(text)
    years_experience = extract_years_experience(text)
    edu_level, edu_labels = extract_education(text)
    return {
        "skills": skills,
        "years_experience": years_experience,
        "education_level": edu_level,
        "education_labels": edu_labels,
    }


def compare_skills(
    resume_skills: Iterable[str],
    jd_skills: Iterable[str],
) -> SkillGapResult:
    """Compute matched, missing, and extra skills plus overlap percentage (0-100)."""
    res_set = {s.strip().lower() for s in resume_skills if s and s.strip()}
    jd_set = {s.strip().lower() for s in jd_skills if s and s.strip()}

    matched = sorted(res_set & jd_set)
    missing = sorted(jd_set - res_set)
    extra = sorted(res_set - jd_set)

    if jd_set:
        overlap_pct = round(100.0 * len(matched) / len(jd_set), 2)
    else:
        overlap_pct = 0.0

    return SkillGapResult(
        resume_skills=sorted(res_set),
        jd_skills=sorted(jd_set),
        matched_skills=matched,
        missing_skills=missing,
        extra_skills=extra,
        overlap_pct=overlap_pct,
    )
