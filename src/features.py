"""Feature engineering pipeline combining NLP, TF-IDF, and semantic signals."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.embeddings import SemanticMatcher
from src.parser import ParsedDocument, parse_resume
from src.skills import SkillGapResult, compare_skills

FEATURE_COLUMNS: list[str] = [
    "embedding_similarity",
    "tfidf_similarity",
    "skill_overlap_ratio",
    "matched_skills_count",
    "missing_skills_count",
    "jd_skills_count",
    "experience_gap",
    "education_match",
    "length_ratio",
]


def compute_tfidf_similarity(
    text_a: str,
    text_b: str,
    vectorizer: Optional[TfidfVectorizer] = None,
) -> float:
    """Compute TF-IDF cosine similarity in [0.0, 1.0] between two documents."""
    if not text_a or not text_a.strip() or not text_b or not text_b.strip():
        return 0.0
    if vectorizer is not None:
        mat = vectorizer.transform([text_a, text_b])
    else:
        local_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        try:
            mat = local_vec.fit_transform([text_a, text_b])
        except ValueError:
            return 0.0
    sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    return float(np.clip(sim, 0.0, 1.0))


def compute_education_match(resume_edu: int, jd_edu: int) -> float:
    """Score degree alignment in [0.0, 1.0] based on parsed education levels."""
    if jd_edu <= 0:
        return 1.0 if resume_edu > 0 else 0.75
    if resume_edu >= jd_edu:
        return 1.0
    if resume_edu == jd_edu - 1:
        return 0.5
    return 0.0


def build_pair_features(
    resume_doc: ParsedDocument,
    jd_doc: ParsedDocument,
    matcher: Optional[SemanticMatcher] = None,
    tfidf_vectorizer: Optional[TfidfVectorizer] = None,
    embedding_sim_override: Optional[float] = None,
    tfidf_sim_override: Optional[float] = None,
) -> tuple[dict[str, float], SkillGapResult]:
    """Build engineered features and skill-gap details for a resume-JD pair."""
    skill_gap = compare_skills(resume_doc.skills, jd_doc.skills)

    if embedding_sim_override is not None:
        emb_sim = float(np.clip(embedding_sim_override, 0.0, 1.0))
    else:
        active_matcher = matcher or SemanticMatcher()
        emb_sim = active_matcher.similarity(resume_doc.raw_text, jd_doc.raw_text)

    if tfidf_sim_override is not None:
        tfidf_sim = float(np.clip(tfidf_sim_override, 0.0, 1.0))
    else:
        res_txt = resume_doc.lemmatized_text or resume_doc.clean_text
        jd_txt = jd_doc.lemmatized_text or jd_doc.clean_text
        tfidf_sim = compute_tfidf_similarity(res_txt, jd_txt, vectorizer=tfidf_vectorizer)

    # Experience gap: positive means resume meets/exceeds JD years; negative means shortfall
    exp_gap = float(np.clip(resume_doc.years_experience - jd_doc.years_experience, -10.0, 15.0))
    edu_match = compute_education_match(resume_doc.education_level, jd_doc.education_level)

    res_words = max(1, len(resume_doc.clean_text.split()))
    jd_words = max(1, len(jd_doc.clean_text.split()))
    length_ratio = float(np.clip(math.log1p(res_words) / math.log1p(max(jd_words, 20)), 0.2, 2.0))

    features = {
        "embedding_similarity": round(emb_sim, 6),
        "tfidf_similarity": round(tfidf_sim, 6),
        "skill_overlap_ratio": round(skill_gap.overlap_pct / 100.0, 6),
        "matched_skills_count": float(len(skill_gap.matched_skills)),
        "missing_skills_count": float(len(skill_gap.missing_skills)),
        "jd_skills_count": float(len(skill_gap.jd_skills)),
        "experience_gap": round(exp_gap, 3),
        "education_match": round(edu_match, 3),
        "length_ratio": round(length_ratio, 6),
    }
    return features, skill_gap


def build_feature_matrix(
    pairs_df: pd.DataFrame,
    matcher: Optional[SemanticMatcher] = None,
    tfidf_vectorizer: Optional[TfidfVectorizer] = None,
) -> pd.DataFrame:
    """Vectorized/batch feature extraction over a DataFrame with resume_text and jd_text."""
    active_matcher = matcher or SemanticMatcher()
    resumes_raw = pairs_df["resume_text"].astype(str).tolist()
    jds_raw = pairs_df["jd_text"].astype(str).tolist()

    res_docs = [parse_resume(txt) for txt in resumes_raw]
    jd_docs = [parse_resume(txt) for txt in jds_raw]

    emb_sims = active_matcher.batch_pair_similarity(resumes_raw, jds_raw)

    res_clean = [d.lemmatized_text or d.clean_text for d in res_docs]
    jd_clean = [d.lemmatized_text or d.clean_text for d in jd_docs]

    vec = tfidf_vectorizer
    if vec is None:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000)
        vec.fit(res_clean + jd_clean)

    res_mat = vec.transform(res_clean)
    jd_mat = vec.transform(jd_clean)
    # Row-wise cosine similarity for L2-normalized TF-IDF matrices
    tfidf_sims = np.asarray(res_mat.multiply(jd_mat).sum(axis=1)).ravel()

    rows: list[dict[str, float]] = []
    for idx, (r_doc, j_doc) in enumerate(zip(res_docs, jd_docs)):
        feats, _ = build_pair_features(
            r_doc,
            j_doc,
            matcher=active_matcher,
            tfidf_vectorizer=vec,
            embedding_sim_override=float(emb_sims[idx]),
            tfidf_sim_override=float(tfidf_sims[idx]),
        )
        rows.append(feats)

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)
