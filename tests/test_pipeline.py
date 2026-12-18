"""Automated tests for parsing, skill extraction, features, scoring, and feedback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_prep import prepare_datasets
from src.feedback import generate_feedback
from src.model import ResumeJobPipeline, score
from src.parser import clean_text, parse_resume
from src.skills import compare_skills, extract_skills

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_clean_text_removes_pii_and_keeps_tech_tokens():
    raw = "Contact me at john@example.com or https://github.com/john. Skills: Python, C++, CI/CD, Node.js!"
    cleaned = clean_text(raw)
    assert "john@example.com" not in cleaned
    assert "https://github.com" not in cleaned
    assert "python" in cleaned
    assert "c++" in cleaned
    assert "ci/cd" in cleaned


def test_skill_extraction_and_gap():
    resume_txt = "Built ML pipelines in Python, PyTorch, scikit-learn, and FastAPI deployed with Docker."
    jd_txt = "Looking for Python, PyTorch, Docker, Kubernetes, and PostgreSQL experience."
    res_skills = extract_skills(resume_txt)
    jd_skills = extract_skills(jd_txt)
    gap = compare_skills(res_skills, jd_skills)

    assert "python" in gap.matched_skills
    assert "pytorch" in gap.matched_skills
    assert "docker" in gap.matched_skills
    assert "kubernetes" in gap.missing_skills
    assert "postgresql" in gap.missing_skills
    assert 0.0 < gap.overlap_pct < 100.0


def test_parse_all_10_sample_pdfs(tmp_path):
    samples_dir = ROOT_DIR / "data" / "samples"
    if not samples_dir.exists() or len(list(samples_dir.glob("*.pdf"))) < 10:
        paths = prepare_datasets(tmp_path, resumes_per_role=5, jds_per_role=3, num_pairs=40)
        samples_dir = paths["samples_dir"]

    pdfs = sorted(samples_dir.glob("*.pdf"))
    assert len(pdfs) >= 10
    for pdf in pdfs[:10]:
        doc = parse_resume(pdf)
        assert doc.page_count >= 1
        assert len(doc.raw_text) > 100
        assert len(doc.skills) >= 3
        assert doc.years_experience >= 1.0


def test_score_pipeline_and_feedback():
    resume = """
    Maya Patel
    maya@example.com | https://github.com/mayapatel
    Summary
    Machine Learning Engineer with 4 years of experience in Python, PyTorch, NLP, and Sentence-BERT.
    Skills
    Python, PyTorch, scikit-learn, Sentence-BERT, FastAPI, Docker, SQL, Git
    Experience
    ML Engineer, Orbit AI (2022 - Present)
    - Built semantic search pipelines with Sentence-BERT and FAISS, improving recall by 24%.
    Education
    M.S. in Computer Science
    """
    jd = """
    Job Title: Machine Learning Engineer
    3+ years of experience required.
    Required Skills: Python, PyTorch, scikit-learn, Sentence-BERT, Docker, Kubernetes, AWS, FastAPI.
    B.S. or M.S. in Computer Science.
    """
    result = score(resume, jd, models_dir=ROOT_DIR / "models")
    assert 0.0 <= result.match_score <= 100.0
    assert result.fit_band in {"Strong Fit", "Good Fit", "Moderate Fit", "Low Fit"}
    assert "python" in result.matched_skills
    assert "kubernetes" in result.missing_skills

    fb = generate_feedback(
        resume_text=resume,
        jd_text=jd,
        missing_skills=result.missing_skills,
        matched_skills=result.matched_skills,
        match_score=result.match_score,
        predicted_role=result.predicted_category,
    )
    assert len(fb.top_improvements) == 5
    assert len(fb.rewritten_summary) > 30
    assert len(fb.suggested_keywords) >= 1


def test_portable_json_and_bootstrap_fallback(tmp_path):
    """Ensure scorer loads portable XGBoost JSON and classifier bootstraps if joblib is missing."""
    models_copy = tmp_path / "models"
    models_copy.mkdir()
    src_json = ROOT_DIR / "models" / "match_scorer.json"
    if src_json.exists():
        (models_copy / "match_scorer.json").write_bytes(src_json.read_bytes())

    pipeline = ResumeJobPipeline(models_dir=models_copy)
    assert pipeline.scorer is not None or not src_json.exists()
    res = pipeline.score("Python PyTorch Machine Learning Engineer 3 years", "Looking for Python PyTorch ML Engineer")
    assert 0.0 <= res.match_score <= 100.0
