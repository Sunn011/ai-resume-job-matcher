"""Streamlit web application for AI Resume & Job Matcher."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feedback import generate_feedback
from src.model import ResumeJobPipeline
from src.parser import parse_resume

st.set_page_config(
    page_title="AI Resume & Job Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.pill-container {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
    margin-bottom: 12px;
}
.pill {
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 500;
    display: inline-block;
}
.pill-matched {
    background-color: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
}
.pill-missing {
    background-color: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
}
.pill-extra {
    background-color: #e0f2fe;
    color: #075985;
    border: 1px solid #7dd3fc;
}
.score-banner {
    padding: 1rem 1.25rem;
    border-radius: 0.75rem;
    border: 1px solid #e2e8f0;
    background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
    margin-bottom: 1rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading NLP, Sentence-BERT & XGBoost models...")
def load_pipeline() -> ResumeJobPipeline:
    """Load and cache the trained ML + DL pipeline across reruns."""
    return ResumeJobPipeline(models_dir=ROOT_DIR / "models")


def load_samples() -> tuple[list[dict], list[dict]]:
    """Load sample resumes and JDs if present."""
    samples_dir = ROOT_DIR / "data" / "samples"
    res_file = samples_dir / "sample_resumes.json"
    jd_file = samples_dir / "sample_jds.json"
    resumes = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else []
    jds = json.loads(jd_file.read_text(encoding="utf-8")) if jd_file.exists() else []
    return resumes, jds


def render_pills(items: list[str], css_class: str, empty_msg: str) -> None:
    if not items:
        st.caption(empty_msg)
        return
    html = "".join(f'<span class="pill {css_class}">{item}</span>' for item in items)
    st.markdown(f'<div class="pill-container">{html}</div>', unsafe_allow_html=True)


def build_markdown_report(result, feedback) -> str:
    lines = [
        "# AI Resume & Job Match Report",
        "",
        f"- **Overall Match Score:** {result.match_score}/100 ({result.fit_band})",
        f"- **Predicted Resume Category:** {result.predicted_category} ({result.category_confidence * 100:.1f}% confidence)",
        f"- **Sentence-BERT Similarity:** {result.embedding_similarity}%",
        f"- **TF-IDF Baseline Similarity:** {result.tfidf_similarity}%",
        f"- **Skill Overlap:** {result.skill_overlap_pct}%",
        f"- **Experience:** Resume ~{result.resume_years_experience:.0f} yrs vs JD ~{result.jd_required_years:.0f} yrs",
        "",
        "## Matched Skills",
        ", ".join(result.matched_skills) or "None",
        "",
        "## Missing Skills",
        ", ".join(result.missing_skills) or "None",
        "",
        "## Top 5 Improvements",
        *[f"{i}. {tip}" for i, tip in enumerate(feedback.top_improvements, start=1)],
        "",
        "## Suggested Rewritten Summary",
        feedback.rewritten_summary,
        "",
        "## Suggested ATS Keywords",
        ", ".join(feedback.suggested_keywords),
    ]
    return "\n".join(lines)


def main() -> None:
    pipeline = load_pipeline()
    sample_resumes, sample_jds = load_samples()

    if "resume_text_input" not in st.session_state:
        st.session_state.resume_text_input = sample_resumes[0]["resume_text"] if sample_resumes else ""
    if "jd_text_input" not in st.session_state:
        st.session_state.jd_text_input = sample_jds[0]["jd_text"] if sample_jds else ""

    with st.sidebar:
        st.header("⚙️ Configuration")
        if sample_resumes and sample_jds:
            st.subheader("1-Click Demo Samples")
            res_options = [f"{r['file']} ({r['category']})" for r in sample_resumes]
            jd_options = [f"{j['jd_id']} — {j['category']}" for j in sample_jds]
            sel_res_idx = st.selectbox("Sample Resume", range(len(res_options)), format_func=lambda i: res_options[i])
            sel_jd_idx = st.selectbox("Sample Job Description", range(len(jd_options)), format_func=lambda i: jd_options[i])
            if st.button("Load Selected Sample Pair", use_container_width=True):
                st.session_state.resume_text_input = sample_resumes[sel_res_idx]["resume_text"]
                st.session_state.jd_text_input = sample_jds[sel_jd_idx]["jd_text"]
                st.rerun()

        st.divider()
        st.subheader("Gen AI Feedback Provider")
        llm_choice = st.selectbox(
            "Provider",
            ["auto", "anthropic", "openai", "local"],
            help="Uses ANTHROPIC_API_KEY or OPENAI_API_KEY from environment if set, or enter a temporary key below. 'local' uses the built-in NLP heuristic analyzer.",
        )
        user_api_key = st.text_input(
            "Optional API Key (session only)",
            type="password",
            placeholder="sk-ant-... or sk-...",
        )

        st.divider()
        st.subheader("Pipeline Info")
        st.caption(f"Embeddings: `{pipeline.matcher.backend_name}`")
        st.caption(f"Scorer: `{type(pipeline.scorer).__name__ if pipeline.scorer else 'heuristic_fallback'}`")
        st.caption(f"Classifier: `{type(pipeline.classifier).__name__ if pipeline.classifier else 'none'}`")

    st.title("🎯 AI Resume & Job Matcher")
    st.markdown(
        "Upload a **PDF/TXT resume** and paste a **job description** to get an ML + Deep Learning match score, "
        "skill-gap analysis, role classification, and AI-tailored resume improvements."
    )

    tab_match, tab_benchmarks = st.tabs(["🔍 Resume & JD Matcher", "📊 Model Benchmarks & EDA"])

    with tab_match:
        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            st.subheader("1. Resume Input")
            uploaded = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf", "txt"])
            resume_source = None
            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                parsed_upload = parse_resume(raw_bytes, is_pdf=uploaded.name.lower().endswith(".pdf"))
                st.success(f"Parsed `{uploaded.name}` ({parsed_upload.page_count} page(s), {len(parsed_upload.skills)} skills detected)")
                resume_source = parsed_upload
                with st.expander("Preview Extracted Resume Text"):
                    st.text(parsed_upload.raw_text[:3000])
            else:
                resume_text = st.text_area(
                    "Or paste resume text",
                    key="resume_text_input",
                    height=280,
                    placeholder="Paste your resume text here or upload a PDF above...",
                )
                resume_source = resume_text

        with col_right:
            st.subheader("2. Job Description")
            jd_text = st.text_area(
                "Paste target job description",
                key="jd_text_input",
                height=345,
                placeholder="Paste the target job description here...",
            )

        run_btn = st.button("🚀 Analyze Resume & Job Match", type="primary", use_container_width=True)

        if run_btn:
            has_resume = (
                (hasattr(resume_source, "raw_text") and bool(resume_source.raw_text.strip()))
                or (isinstance(resume_source, str) and bool(resume_source.strip()))
            )
            if not has_resume or not jd_text.strip():
                st.warning("Please provide both a resume (upload PDF or paste text) and a job description.")
            else:
                with st.spinner("Running NLP parsing, Sentence-BERT embeddings, XGBoost scoring, and feedback generation..."):
                    result = pipeline.score(resume_source, jd_text)
                    provider_arg = "local_only" if llm_choice == "local" else llm_choice
                    feedback = generate_feedback(
                        resume_text=result.resume_doc.raw_text if result.resume_doc else "",
                        jd_text=jd_text,
                        missing_skills=result.missing_skills,
                        matched_skills=result.matched_skills,
                        match_score=result.match_score,
                        predicted_role=result.predicted_category,
                        provider=provider_arg,
                        api_key=user_api_key.strip() or None,
                    )

                st.divider()
                st.markdown(
                    f"""<div class="score-banner">
                        <strong>Overall Verdict:</strong> {result.fit_band} ({result.match_score}/100) &nbsp;|&nbsp;
                        <strong>Predicted Resume Role:</strong> {result.predicted_category} ({result.category_confidence * 100:.1f}% confidence)
                    </div>""",
                    unsafe_allow_html=True,
                )

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Match Score", f"{result.match_score}/100", result.fit_band)
                m2.metric("SBERT Semantic", f"{result.embedding_similarity}%")
                m3.metric("TF-IDF Baseline", f"{result.tfidf_similarity}%")
                m4.metric("Skill Overlap", f"{result.skill_overlap_pct}%")
                exp_delta = f"{result.experience_gap:+.0f} yrs vs JD" if result.jd_required_years > 0 else "N/A"
                m5.metric("Experience", f"{result.resume_years_experience:.0f} yrs", exp_delta)

                st.subheader("🧩 Skill-Gap Analysis")
                sk_c1, sk_c2, sk_c3 = st.columns(3)
                with sk_c1:
                    st.markdown(f"**Matched Skills ({len(result.matched_skills)})**")
                    render_pills(result.matched_skills, "pill-matched", "No matching skills detected.")
                with sk_c2:
                    st.markdown(f"**Missing JD Skills ({len(result.missing_skills)})**")
                    render_pills(result.missing_skills, "pill-missing", "No missing skills detected!")
                with sk_c3:
                    st.markdown(f"**Bonus Resume Skills ({len(result.extra_skills)})**")
                    render_pills(result.extra_skills, "pill-extra", "No extra skills detected.")

                ch_c1, ch_c2 = st.columns(2, gap="large")
                with ch_c1:
                    st.subheader("📈 Engineered Match Signals")
                    signal_df = pd.DataFrame(
                        [
                            {"Signal": "Sentence-BERT Similarity", "Score (%)": result.embedding_similarity},
                            {"Signal": "TF-IDF Cosine Similarity", "Score (%)": result.tfidf_similarity},
                            {"Signal": "Skill Overlap", "Score (%)": result.skill_overlap_pct},
                            {"Signal": "Education Match", "Score (%)": round(result.education_match * 100, 1)},
                        ]
                    )
                    chart = (
                        alt.Chart(signal_df)
                        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                        .encode(
                            x=alt.X("Score (%):Q", scale=alt.Scale(domain=[0, 100])),
                            y=alt.Y("Signal:N", sort="-x"),
                            color=alt.value("#4f46e5"),
                            tooltip=["Signal", "Score (%)"],
                        )
                        .properties(height=200)
                    )
                    st.altair_chart(chart, use_container_width=True)

                with ch_c2:
                    st.subheader("🏷️ Top Predicted Job Roles")
                    role_df = pd.DataFrame(
                        [{"Role": r, "Confidence (%)": round(p * 100, 1)} for r, p in result.top_categories]
                    )
                    st.dataframe(role_df, hide_index=True, use_container_width=True)

                    if result.section_similarities:
                        st.markdown("**Section-by-Section JD Alignment**")
                        sec_df = pd.DataFrame(
                            [
                                {"Section": k.title(), "Semantic Match (%)": round(v * 100, 1)}
                                for k, v in result.section_similarities.items()
                            ]
                        )
                        st.dataframe(sec_df, hide_index=True, use_container_width=True)

                st.subheader("✨ AI Resume Feedback & Tailored Rewrite")
                st.caption(f"Source: `{feedback.provider}` — {feedback.note}")

                fb_c1, fb_c2 = st.columns([3, 2], gap="large")
                with fb_c1:
                    st.markdown("**Top 5 Actionable Improvements**")
                    for idx, item in enumerate(feedback.top_improvements, start=1):
                        st.markdown(f"{idx}. {item}")

                    st.markdown("**Tailored Professional Summary**")
                    st.code(feedback.rewritten_summary, language=None)

                with fb_c2:
                    st.markdown("**Suggested ATS Keywords**")
                    render_pills(feedback.suggested_keywords, "pill-extra", "No additional keywords.")

                    report_md = build_markdown_report(result, feedback)
                    st.download_button(
                        "⬇️ Download Match Report (.md)",
                        data=report_md,
                        file_name="resume_match_report.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )

    with tab_benchmarks:
        st.subheader("Experiment Results & Architecture Evaluation")
        metrics = pipeline.metrics
        if not metrics:
            st.info("Run `python scripts/train_and_evaluate.py` to generate training metrics and plots.")
        else:
            ds_info = metrics.get("dataset", {})
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Resumes Corpus", ds_info.get("num_resumes", 0))
            b2.metric("Job Categories", ds_info.get("num_categories", 0))
            b3.metric("Labeled Pairs", ds_info.get("num_pairs", 0))
            b4.metric("Embedding Model", ds_info.get("embedding_backend", "N/A"))

            st.markdown("#### 1. Job Category Classifier Comparison (TF-IDF + Stratified 80/20 Split)")
            st.dataframe(pd.DataFrame(metrics["classifier_comparison"]), hide_index=True, use_container_width=True)

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### 2. TF-IDF Baseline vs Sentence-BERT Separation")
                tvs = metrics["tfidf_vs_sbert"]
                tvs_df = pd.DataFrame(
                    [
                        {
                            "Method": "TF-IDF Cosine",
                            "Same-Role Mean": tvs["tfidf_same_role_mean"],
                            "Cross-Role Mean": tvs["tfidf_cross_role_mean"],
                            "Separation Gap": tvs["tfidf_separation_gap"],
                        },
                        {
                            "Method": "Sentence-BERT (all-MiniLM-L6-v2)",
                            "Same-Role Mean": tvs["sbert_same_role_mean"],
                            "Cross-Role Mean": tvs["sbert_cross_role_mean"],
                            "Separation Gap": tvs["sbert_separation_gap"],
                        },
                    ]
                )
                st.dataframe(tvs_df, hide_index=True, use_container_width=True)

            with c_right:
                st.markdown("#### 3. Match Score Regressor Comparison (Hybrid ML + DL Features)")
                st.dataframe(pd.DataFrame(metrics["scorer_comparison"]), hide_index=True, use_container_width=True)

            figs_dir = ROOT_DIR / "reports" / "figures"
            if figs_dir.exists():
                fig_files = sorted(figs_dir.glob("*.png"))
                if fig_files:
                    st.markdown("#### 4. EDA & Evaluation Visualizations")
                    for i in range(0, len(fig_files), 2):
                        cols = st.columns(2)
                        for j, col in enumerate(cols):
                            if i + j < len(fig_files):
                                img_path = fig_files[i + j]
                                col.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), use_container_width=True)


if __name__ == "__main__":
    main()
