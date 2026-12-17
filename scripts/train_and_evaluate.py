"""End-to-end dataset generation, model training, PDF verification, and plot generation."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_prep import prepare_datasets
from src.model import ResumeJobPipeline, train_pipeline
from src.parser import parse_resume


def generate_eda_and_eval_plots(
    resumes_csv: Path,
    pairs_csv: Path,
    metrics: dict,
    figures_dir: Path,
) -> list[Path]:
    """Create publication-ready EDA and model evaluation charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    saved: list[Path] = []

    resumes_df = pd.read_csv(resumes_csv)
    pairs_df = pd.read_csv(pairs_csv)
    resumes_df["word_count"] = resumes_df["resume_text"].astype(str).str.split().str.len()

    # Plot 1: Category distribution
    fig, ax = plt.subplots(figsize=(9, 4.8))
    order = resumes_df["category"].value_counts().index
    sns.countplot(data=resumes_df, y="category", order=order, ax=ax, hue="category", legend=False)
    ax.set_title("Resume Dataset Distribution by Job Category")
    ax.set_xlabel("Number of Resumes")
    ax.set_ylabel("Job Category")
    fig.tight_layout()
    p1 = figures_dir / "01_category_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Text length distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.histplot(resumes_df["word_count"], bins=24, kde=True, ax=ax, color="#2563eb")
    ax.set_title("Resume Word Count Distribution")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    p2 = figures_dir / "02_text_length_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # Plot 3: Top extracted skills across dataset
    skill_counts: Counter[str] = Counter()
    for skills_str in resumes_df["skills_list"].dropna():
        for s in str(skills_str).split(","):
            s = s.strip()
            if s:
                skill_counts[s] += 1
    top_skills = skill_counts.most_common(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels, counts = zip(*top_skills)
    sns.barplot(x=list(counts), y=list(labels), ax=ax, color="#0d9488")
    ax.set_title("Top 15 Skills Across Resume Dataset")
    ax.set_xlabel("Occurrences")
    ax.set_ylabel("Skill")
    fig.tight_layout()
    p3 = figures_dir / "03_top_skills.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # Plot 4: Fit score distribution (Same-Role vs Cross-Role pairs)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    pairs_df["Pair Type"] = np.where(pairs_df["same_category"] == 1, "Same Role", "Cross Role")
    sns.histplot(
        data=pairs_df,
        x="fit_score",
        hue="Pair Type",
        bins=24,
        kde=True,
        ax=ax,
    )
    ax.set_title("Pair Fit Score Distribution: Same-Role vs Cross-Role")
    ax.set_xlabel("Ground-Truth Fit Score (0-100)")
    fig.tight_layout()
    p4 = figures_dir / "04_fit_score_distribution.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # Plot 5: Confusion Matrix for Job Category Classifier
    cm = np.array(metrics["confusion_matrix"])
    cm_labels = metrics["confusion_matrix_labels"]
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=cm_labels,
        yticklabels=cm_labels,
        ax=ax,
    )
    ax.set_title(f"Job Category Confusion Matrix ({metrics['best_classifier']})")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("True Category")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    p5 = figures_dir / "05_confusion_matrix.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # Plot 6: TF-IDF vs Sentence-BERT separation comparison
    tvs = metrics["tfidf_vs_sbert"]
    comp_df = pd.DataFrame(
        [
            {"Method": "TF-IDF Cosine", "Pair Type": "Same Role", "Mean Similarity": tvs["tfidf_same_role_mean"]},
            {"Method": "TF-IDF Cosine", "Pair Type": "Cross Role", "Mean Similarity": tvs["tfidf_cross_role_mean"]},
            {"Method": "Sentence-BERT", "Pair Type": "Same Role", "Mean Similarity": tvs["sbert_same_role_mean"]},
            {"Method": "Sentence-BERT", "Pair Type": "Cross Role", "Mean Similarity": tvs["sbert_cross_role_mean"]},
        ]
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.barplot(data=comp_df, x="Method", y="Mean Similarity", hue="Pair Type", ax=ax)
    ax.set_title("TF-IDF Baseline vs Sentence-BERT Semantic Separation")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    p6 = figures_dir / "06_tfidf_vs_sbert.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    # Plot 7: XGBoost Feature Importance
    fi = metrics["feature_importance"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(x=list(fi.values()), y=list(fi.keys()), ax=ax, color="#4f46e5")
    ax.set_title("XGBoost Match Scorer Feature Importance")
    ax.set_xlabel("Relative Importance")
    ax.set_ylabel("Engineered Feature")
    fig.tight_layout()
    p7 = figures_dir / "07_xgboost_feature_importance.png"
    fig.savefig(p7, dpi=150)
    plt.close(fig)
    saved.append(p7)

    return saved


def verify_sample_pdfs(samples_dir: Path, pipeline: ResumeJobPipeline) -> list[dict]:
    """Parse all 10 sample PDFs and score each against a matching sample JD."""
    sample_jds = json.loads((samples_dir / "sample_jds.json").read_text(encoding="utf-8"))
    jd_by_role = {j["category"]: j["jd_text"] for j in sample_jds}

    results = []
    for pdf_path in sorted(samples_dir.glob("*.pdf")):
        doc = parse_resume(pdf_path)
        # Match against the first JD whose role slug appears in filename
        matched_role = next(
            (role for role in jd_by_role if role.lower().replace(" ", "_").replace("&", "and") in pdf_path.name),
            sample_jds[0]["category"],
        )
        res = pipeline.score(doc, jd_by_role[matched_role])
        results.append(
            {
                "file": pdf_path.name,
                "pages": doc.page_count,
                "skills_found": len(doc.skills),
                "predicted_category": res.predicted_category,
                "target_role": matched_role,
                "match_score": res.match_score,
            }
        )
    return results


def main() -> None:
    print("1/4 Preparing datasets and 10 sample PDF resumes...")
    paths = prepare_datasets(ROOT_DIR)

    print("2/4 Training TF-IDF classifiers, Sentence-BERT matcher, and XGBoost scorer...")
    metrics = train_pipeline(
        resumes_csv=paths["resumes_csv"],
        pairs_csv=paths["pairs_csv"],
        models_dir=ROOT_DIR / "models",
    )

    print("3/4 Generating EDA and evaluation plots...")
    plots = generate_eda_and_eval_plots(
        resumes_csv=paths["resumes_csv"],
        pairs_csv=paths["pairs_csv"],
        metrics=metrics,
        figures_dir=ROOT_DIR / "reports" / "figures",
    )

    print("4/4 Verifying parser and pipeline on 10 sample PDFs...")
    pipeline = ResumeJobPipeline(ROOT_DIR / "models")
    pdf_checks = verify_sample_pdfs(paths["samples_dir"], pipeline)

    print("\n=== SUMMARY ===")
    print("Embedding backend:", metrics["dataset"]["embedding_backend"])
    print("Classifier comparison:", json.dumps(metrics["classifier_comparison"], indent=2))
    print("TF-IDF vs SBERT:", json.dumps(metrics["tfidf_vs_sbert"], indent=2))
    print("Scorer comparison:", json.dumps(metrics["scorer_comparison"], indent=2))
    print("Feature importance:", json.dumps(metrics["feature_importance"], indent=2))
    print(f"Generated {len(plots)} plots in reports/figures/")
    print("Sample PDF checks:")
    for item in pdf_checks:
        print(" ", item)


if __name__ == "__main__":
    main()
