"""ML training, evaluation, and unified score(resume, jd) inference pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from xgboost import XGBRegressor

from src.embeddings import SemanticMatcher
from src.features import FEATURE_COLUMNS, build_feature_matrix, build_pair_features
from src.parser import ParsedDocument, parse_resume
from src.skills import SkillGapResult

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class MatchResult:
    """Complete evaluation output returned by score(resume, jd)."""

    match_score: float
    fit_band: str
    predicted_category: str
    category_confidence: float
    top_categories: list[tuple[str, float]] = field(default_factory=list)
    embedding_similarity: float = 0.0
    tfidf_similarity: float = 0.0
    skill_overlap_pct: float = 0.0
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    extra_skills: list[str] = field(default_factory=list)
    resume_years_experience: float = 0.0
    jd_required_years: float = 0.0
    experience_gap: float = 0.0
    education_match: float = 0.0
    features: dict[str, float] = field(default_factory=dict)
    section_similarities: dict[str, float] = field(default_factory=dict)
    embedding_backend: str = ""
    scorer_backend: str = ""
    resume_doc: Optional[ParsedDocument] = None
    jd_doc: Optional[ParsedDocument] = None


def _fit_band(score_val: float) -> str:
    if score_val >= 80:
        return "Strong Fit"
    if score_val >= 60:
        return "Good Fit"
    if score_val >= 40:
        return "Moderate Fit"
    return "Low Fit"


def train_pipeline(
    resumes_csv: Union[str, Path],
    pairs_csv: Union[str, Path],
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train classifier baselines + XGBoost match scorer and save artifacts + metrics."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resumes_df = pd.read_csv(resumes_csv)
    pairs_df = pd.read_csv(pairs_csv)

    # 1. Clean lemmatized text for TF-IDF job category classification
    parsed_resumes = [parse_resume(t) for t in resumes_df["resume_text"].astype(str)]
    resumes_df["clean_nlp_text"] = [d.lemmatized_text or d.clean_text for d in parsed_resumes]

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        resumes_df["clean_nlp_text"],
        resumes_df["category"],
        test_size=0.2,
        stratify=resumes_df["category"],
        random_state=random_state,
    )

    tfidf_vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=8000,
        sublinear_tf=True,
    )
    X_train_vec = tfidf_vec.fit_transform(X_train_txt)
    X_test_vec = tfidf_vec.transform(X_test_txt)

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1500, C=2.0, random_state=random_state),
        "Linear SVM": LinearSVC(C=1.0, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
    }

    classifier_results: list[dict[str, Any]] = []
    trained_classifiers: dict[str, Any] = {}
    best_clf_name = ""
    best_clf_f1 = -1.0
    best_cm: list[list[int]] = []
    labels_sorted = sorted(resumes_df["category"].unique().tolist())

    for name, clf in classifiers.items():
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        classifier_results.append(
            {
                "model": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
            }
        )
        trained_classifiers[name] = clf
        if f1 > best_clf_f1:
            best_clf_f1 = f1
            best_clf_name = name
            best_cm = confusion_matrix(y_test, preds, labels=labels_sorted).tolist()

    # Keep Logistic Regression if tied so probabilities are natively calibrated
    best_clf = trained_classifiers.get("Logistic Regression")
    if best_clf_name != "Logistic Regression":
        lr_f1 = next(r["f1_score"] for r in classifier_results if r["model"] == "Logistic Regression")
        if lr_f1 < best_clf_f1:
            best_clf = trained_classifiers[best_clf_name]
        else:
            best_clf_name = "Logistic Regression"

    # 2. Build hybrid ML + DL features on resume-job pairs
    matcher = SemanticMatcher()
    X_pairs = build_feature_matrix(pairs_df, matcher=matcher, tfidf_vectorizer=tfidf_vec)
    y_pairs = pairs_df["fit_score"].astype(float).values

    # Compare TF-IDF similarity vs SBERT embedding similarity on same-role vs cross-role pairs
    same_mask = pairs_df["same_category"].astype(int).values == 1
    tfidf_same = float(X_pairs.loc[same_mask, "tfidf_similarity"].mean())
    tfidf_diff = float(X_pairs.loc[~same_mask, "tfidf_similarity"].mean())
    sbert_same = float(X_pairs.loc[same_mask, "embedding_similarity"].mean())
    sbert_diff = float(X_pairs.loc[~same_mask, "embedding_similarity"].mean())

    X_p_train, X_p_test, y_p_train, y_p_test = train_test_split(
        X_pairs[FEATURE_COLUMNS],
        y_pairs,
        test_size=0.2,
        random_state=random_state,
    )

    regressors = {
        "XGBoost Regressor": XGBRegressor(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            objective="reg:squarederror",
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250,
            max_depth=8,
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    scorer_results: list[dict[str, Any]] = []
    best_reg_name = ""
    best_reg_rmse = float("inf")
    best_reg = None

    for name, reg in regressors.items():
        reg.fit(X_p_train, y_p_train)
        preds = np.clip(reg.predict(X_p_test), 0.0, 100.0)
        rmse = float(root_mean_squared_error(y_p_test, preds))
        mae = float(mean_absolute_error(y_p_test, preds))
        r2 = float(r2_score(y_p_test, preds))
        scorer_results.append(
            {
                "model": name,
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
            }
        )
        if rmse < best_reg_rmse:
            best_reg_rmse = rmse
            best_reg_name = name
            best_reg = reg

    xgb_model = regressors["XGBoost Regressor"]
    feature_importance = {
        col: round(float(imp), 4)
        for col, imp in sorted(
            zip(FEATURE_COLUMNS, xgb_model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    # Save artifacts (XGBoost JSON is portable across Python and scikit-learn versions)
    joblib.dump(tfidf_vec, out_dir / "tfidf_vectorizer.joblib")
    joblib.dump(best_clf, out_dir / "job_classifier.joblib")
    xgb_model.save_model(str(out_dir / "match_scorer.json"))

    metrics_summary = {
        "dataset": {
            "num_resumes": int(len(resumes_df)),
            "num_categories": int(len(labels_sorted)),
            "categories": labels_sorted,
            "num_pairs": int(len(pairs_df)),
            "embedding_backend": matcher.backend_name,
        },
        "classifier_comparison": classifier_results,
        "best_classifier": best_clf_name,
        "confusion_matrix_labels": labels_sorted,
        "confusion_matrix": best_cm,
        "tfidf_vs_sbert": {
            "tfidf_same_role_mean": round(tfidf_same, 4),
            "tfidf_cross_role_mean": round(tfidf_diff, 4),
            "tfidf_separation_gap": round(tfidf_same - tfidf_diff, 4),
            "sbert_same_role_mean": round(sbert_same, 4),
            "sbert_cross_role_mean": round(sbert_diff, 4),
            "sbert_separation_gap": round(sbert_same - sbert_diff, 4),
        },
        "scorer_comparison": scorer_results,
        "best_scorer": best_reg_name,
        "feature_importance": feature_importance,
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(metrics_summary, indent=2),
        encoding="utf-8",
    )
    return metrics_summary


class ResumeJobPipeline:
    """Loaded inference pipeline for job classification and match scoring."""

    def __init__(self, models_dir: Union[str, Path] = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.tfidf_vec: Optional[TfidfVectorizer] = None
        self.classifier = None
        self.scorer = None
        self.metrics: dict[str, Any] = {}
        self.matcher = SemanticMatcher()
        self._load_artifacts()

    def _bootstrap_text_classifier(self) -> None:
        """Fit TF-IDF + LogisticRegression from raw resumes CSV if pickled artifacts are incompatible."""
        resumes_csv = self.models_dir.parent / "data" / "raw" / "resumes.csv"
        if not resumes_csv.exists():
            return
        try:
            df = pd.read_csv(resumes_csv)
            texts = [
                (parse_resume(t).lemmatized_text or parse_resume(t).clean_text)
                for t in df["resume_text"].astype(str)
            ]
            vec = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=8000,
                sublinear_tf=True,
            )
            X_vec = vec.fit_transform(texts)
            clf = LogisticRegression(max_iter=1500, C=2.0, random_state=42)
            clf.fit(X_vec, df["category"])
            self.tfidf_vec = vec
            self.classifier = clf
        except Exception:
            self.tfidf_vec = None
            self.classifier = None

    def _load_artifacts(self) -> None:
        vec_path = self.models_dir / "tfidf_vectorizer.joblib"
        clf_path = self.models_dir / "job_classifier.joblib"
        xgb_json_path = self.models_dir / "match_scorer.json"
        reg_path = self.models_dir / "match_scorer.joblib"
        metrics_path = self.models_dir / "metrics_summary.json"

        try:
            if vec_path.exists():
                self.tfidf_vec = joblib.load(vec_path)
            if clf_path.exists():
                self.classifier = joblib.load(clf_path)
        except Exception:
            self.tfidf_vec = None
            self.classifier = None

        if self.tfidf_vec is None or self.classifier is None:
            self._bootstrap_text_classifier()

        if xgb_json_path.exists():
            try:
                xgb_reg = XGBRegressor()
                xgb_reg.load_model(str(xgb_json_path))
                self.scorer = xgb_reg
            except Exception:
                self.scorer = None
        elif reg_path.exists():
            try:
                self.scorer = joblib.load(reg_path)
            except Exception:
                self.scorer = None

        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    def predict_category(self, doc: ParsedDocument) -> tuple[str, float, list[tuple[str, float]]]:
        """Predict job role category and probabilities for a parsed resume."""
        if self.classifier is None or self.tfidf_vec is None:
            return "General Software / Tech", 0.5, [("General Software / Tech", 0.5)]

        text_for_vec = doc.lemmatized_text or doc.clean_text
        vec = self.tfidf_vec.transform([text_for_vec])

        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(vec)[0]
            classes = list(self.classifier.classes_)
            ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
            top_cat, top_prob = ranked[0]
            return str(top_cat), round(float(top_prob), 4), [(str(c), round(float(p), 4)) for c, p in ranked[:3]]

        pred = str(self.classifier.predict(vec)[0])
        if hasattr(self.classifier, "decision_function"):
            raw = np.asarray(self.classifier.decision_function(vec)[0], dtype=float)
            exp = np.exp(raw - np.max(raw))
            probs = exp / exp.sum()
            classes = list(self.classifier.classes_)
            ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
            return pred, round(float(ranked[0][1]), 4), [(str(c), round(float(p), 4)) for c, p in ranked[:3]]

        return pred, 1.0, [(pred, 1.0)]

    def score(
        self,
        resume: Union[str, Path, bytes, ParsedDocument],
        jd: Union[str, ParsedDocument],
    ) -> MatchResult:
        """Run end-to-end parsing, skill extraction, semantic matching, and ML scoring."""
        resume_doc = resume if isinstance(resume, ParsedDocument) else parse_resume(resume)
        jd_doc = jd if isinstance(jd, ParsedDocument) else parse_resume(jd)

        features, skill_gap = build_pair_features(
            resume_doc=resume_doc,
            jd_doc=jd_doc,
            matcher=self.matcher,
            tfidf_vectorizer=self.tfidf_vec,
        )

        pred_cat, cat_conf, top_cats = self.predict_category(resume_doc)

        if self.scorer is not None:
            feat_df = pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
            raw_score = float(self.scorer.predict(feat_df)[0])
            scorer_backend = type(self.scorer).__name__
        else:
            # Deterministic fallback formula if model artifacts aren't trained yet
            exp_component = 1.0 if features["experience_gap"] >= 0 else max(0.0, 1.0 + features["experience_gap"] * 0.15)
            raw_score = 100.0 * (
                0.42 * features["embedding_similarity"]
                + 0.35 * features["skill_overlap_ratio"]
                + 0.13 * features["tfidf_similarity"]
                + 0.10 * exp_component
            )
            scorer_backend = "heuristic_fallback"

        final_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)
        sec_sims = self.matcher.section_similarities(resume_doc.sections, jd_doc.raw_text)

        return MatchResult(
            match_score=final_score,
            fit_band=_fit_band(final_score),
            predicted_category=pred_cat,
            category_confidence=cat_conf,
            top_categories=top_cats,
            embedding_similarity=round(features["embedding_similarity"] * 100.0, 1),
            tfidf_similarity=round(features["tfidf_similarity"] * 100.0, 1),
            skill_overlap_pct=skill_gap.overlap_pct,
            matched_skills=skill_gap.matched_skills,
            missing_skills=skill_gap.missing_skills,
            extra_skills=skill_gap.extra_skills,
            resume_years_experience=resume_doc.years_experience,
            jd_required_years=jd_doc.years_experience,
            experience_gap=features["experience_gap"],
            education_match=features["education_match"],
            features=features,
            section_similarities=sec_sims,
            embedding_backend=self.matcher.backend_name,
            scorer_backend=scorer_backend,
            resume_doc=resume_doc,
            jd_doc=jd_doc,
        )


_DEFAULT_PIPELINE: Optional[ResumeJobPipeline] = None


def score(
    resume: Union[str, Path, bytes, ParsedDocument],
    jd: Union[str, ParsedDocument],
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
) -> MatchResult:
    """Convenience top-level function matching Phase 5 spec: score(resume, jd)."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None or Path(models_dir) != _DEFAULT_PIPELINE.models_dir:
        _DEFAULT_PIPELINE = ResumeJobPipeline(models_dir=models_dir)
    return _DEFAULT_PIPELINE.score(resume, jd)
