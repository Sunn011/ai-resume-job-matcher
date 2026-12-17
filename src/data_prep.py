"""Dataset generation, Kaggle CSV ingestion, and sample PDF creation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import pandas as pd

ROLE_PROFILES: dict[str, dict] = {
    "Data Scientist": {
        "core_skills": ["python", "sql", "pandas", "numpy", "scikit-learn", "machine learning", "statistics", "matplotlib", "seaborn", "a/b testing"],
        "bonus_skills": ["pytorch", "xgboost", "nlp", "sentence-transformers", "tableau", "pyspark", "feature engineering", "aws"],
        "titles": ["Data Scientist", "Senior Data Scientist", "Applied Data Scientist", "Associate Data Scientist"],
        "degrees": ["M.S. in Data Science", "B.S. in Statistics", "M.Sc. in Applied Mathematics", "Ph.D. in Quantitative Economics"],
        "bullets": [
            "Built predictive churn and propensity models using XGBoost and scikit-learn, lifting retention by {m1}%.",
            "Designed and analyzed {m2}+ A/B experiments across checkout and onboarding funnels using SQL and Python.",
            "Engineered automated feature pipelines in pandas and PySpark processing {m3}M+ daily events.",
            "Communicated model insights and KPI dashboards to product leadership via matplotlib and Tableau.",
        ],
    },
    "Machine Learning Engineer": {
        "core_skills": ["python", "pytorch", "scikit-learn", "deep learning", "nlp", "hugging face", "docker", "fastapi", "mlops", "git"],
        "bonus_skills": ["sentence-transformers", "xgboost", "bert", "llm", "rag", "faiss", "aws", "kubernetes", "mlflow", "spacy"],
        "titles": ["Machine Learning Engineer", "AI/ML Engineer", "NLP Engineer", "Senior ML Engineer"],
        "degrees": ["M.S. in Computer Science", "B.Tech in Artificial Intelligence", "M.Tech in Machine Learning", "B.S. in Computer Engineering"],
        "bullets": [
            "Trained and fine-tuned Sentence-BERT and transformer ranking models in PyTorch, improving NDCG@10 by {m1}%.",
            "Deployed low-latency FastAPI inference microservices in Docker on AWS, serving {m2}K+ requests/day under 45ms p95.",
            "Built RAG and LLM evaluation pipelines with Hugging Face, FAISS vector search, and MLflow experiment tracking.",
            "Automated CI/CD training and validation workflows reducing model release cycle from 2 weeks to {m3} days.",
        ],
    },
    "Backend Engineer": {
        "core_skills": ["python", "sql", "postgresql", "rest api", "fastapi", "docker", "git", "linux", "redis", "pytest"],
        "bonus_skills": ["microservices", "kafka", "aws", "kubernetes", "graphql", "django", "node.js", "ci/cd", "elasticsearch"],
        "titles": ["Backend Engineer", "Software Engineer - Backend", "API Platform Engineer", "Senior Backend Developer"],
        "degrees": ["B.S. in Computer Science", "B.Tech in Information Technology", "M.S. in Software Engineering"],
        "bullets": [
            "Architected high-throughput REST APIs in FastAPI and PostgreSQL handling {m2}K+ RPM with 99.95% uptime.",
            "Introduced Redis caching and query indexing that cut p99 database latency by {m1}%.",
            "Designed event-driven microservices with Kafka and Docker, eliminating single points of failure.",
            "Maintained {m3}%+ automated unit and integration test coverage using pytest and GitHub Actions CI/CD.",
        ],
    },
    "Frontend Developer": {
        "core_skills": ["javascript", "typescript", "react", "html", "css", "git", "rest api", "tailwind css"],
        "bonus_skills": ["next.js", "vue.js", "graphql", "pytest", "selenium", "ci/cd", "docker", "agile"],
        "titles": ["Frontend Developer", "React Engineer", "UI Software Engineer", "Senior Frontend Engineer"],
        "degrees": ["B.S. in Computer Science", "B.A. in Interactive Media", "B.Tech in Computer Engineering"],
        "bullets": [
            "Built modular React and TypeScript design system components used across {m3} customer-facing web apps.",
            "Optimized bundle splitting, Core Web Vitals, and Lighthouse performance scores by {m1}%.",
            "Integrated GraphQL and REST APIs with optimistic UI updates and comprehensive Playwright E2E tests.",
            "Collaborated closely with designers in Agile sprints to ship accessible WCAG-compliant interfaces to {m2}K+ users.",
        ],
    },
    "Data Analyst": {
        "core_skills": ["sql", "excel", "python", "pandas", "tableau", "power bi", "data analysis", "matplotlib"],
        "bonus_skills": ["bigquery", "snowflake", "a/b testing", "seaborn", "etl", "dbt", "git"],
        "titles": ["Data Analyst", "Business Intelligence Analyst", "Product Data Analyst", "Senior Analytics Specialist"],
        "degrees": ["B.S. in Business Analytics", "B.S. in Economics", "M.S. in Analytics"],
        "bullets": [
            "Created executive Tableau and Power BI dashboards tracking revenue, funnel conversion, and cohort retention.",
            "Wrote complex SQL and dbt transformations on Snowflake, saving {m3} hours/week of manual reporting.",
            "Identified pricing and funnel bottlenecks through cohort analysis, driving a {m1}% lift in activation.",
            "Partnered with finance and product teams to define {m2}+ standardized KPI metrics across departments.",
        ],
    },
    "DevOps & Cloud Engineer": {
        "core_skills": ["aws", "docker", "kubernetes", "terraform", "linux", "ci/cd", "git", "bash"],
        "bonus_skills": ["python", "gcp", "azure", "nginx", "redis", "elasticsearch", "microservices"],
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Infrastructure Engineer", "Platform Engineer"],
        "degrees": ["B.S. in Information Systems", "B.Tech in Computer Science", "B.S. in Network Engineering"],
        "bullets": [
            "Provisioned multi-region AWS EKS Kubernetes clusters using Terraform modules and GitOps workflows.",
            "Built GitHub Actions CI/CD pipelines with automated security scanning, cutting deployment failures by {m1}%.",
            "Reduced cloud compute spend by {m2}% through autoscaling policies, spot instances, and container right-sizing.",
            "Managed Linux production fleets and observability alerts achieving {m3}.9% SLA availability.",
        ],
    },
    "Product Manager": {
        "core_skills": ["product management", "agile", "sql", "a/b testing", "data analysis", "jira"],
        "bonus_skills": ["python", "tableau", "power bi", "llm", "rest api", "excel"],
        "titles": ["Product Manager", "Technical Product Manager", "Associate Product Manager", "Senior Product Manager"],
        "degrees": ["M.B.A.", "B.S. in Engineering Management", "B.A. in Economics", "B.S. in Computer Science"],
        "bullets": [
            "Owned end-to-end product roadmap for B2B SaaS analytics suite serving {m2}K+ monthly active users.",
            "Led cross-functional squads of {m3} engineers and designers using Scrum sprints and clear PRDs.",
            "Launched AI-assisted search onboarding validated via A/B testing, improving 30-day retention by {m1}%.",
            "Queried SQL and Tableau funnels daily to prioritize backlog items by projected revenue impact.",
        ],
    },
    "Cybersecurity Analyst": {
        "core_skills": ["cybersecurity", "linux", "siem", "python", "oauth", "bash"],
        "bonus_skills": ["aws", "docker", "kubernetes", "sql", "ci/cd", "git"],
        "titles": ["Cybersecurity Analyst", "Security Operations Engineer", "Application Security Engineer", "SOC Analyst"],
        "degrees": ["B.S. in Cybersecurity", "M.S. in Information Security", "B.S. in Computer Science"],
        "bullets": [
            "Triaged and investigated SIEM security alerts in Splunk, reducing mean time to respond by {m1}%.",
            "Conducted OWASP vulnerability assessments and automated Python threat-hunting scripts across {m2}+ endpoints.",
            "Hardened OAuth2/JWT authentication flows and Linux container baselines across AWS environments.",
            "Authored incident playbooks and conducted {m3} tabletop drills for engineering and IT teams.",
        ],
    },
}

FIRST_NAMES = ["Aarav", "Priya", "Maya", "Liam", "Sofia", "Noah", "Elena", "Rohan", "Chloe", "Daniel", "Zara", "Lucas"]
LAST_NAMES = ["Sharma", "Patel", "Chen", "Nguyen", "Garcia", "Miller", "Kapoor", "Kim", "Brooks", "Verma", "Diaz", "Singh"]
COMPANIES = ["NovaTech", "CloudScale", "DataPulse", "Vertex Systems", "FinStack", "AstraLabs", "Orbit AI", "CoreGrid"]


def _format_bullets(templates: list[str], rng: random.Random) -> list[str]:
    formatted = []
    for tpl in templates:
        formatted.append(
            tpl.format(
                m1=rng.randint(12, 42),
                m2=rng.randint(15, 90),
                m3=rng.randint(3, 18),
            )
        )
    return formatted


def generate_resume_record(role: str, idx: int, rng: random.Random) -> dict[str, object]:
    """Synthesize a realistic resume text with varied seniority and skills."""
    profile = ROLE_PROFILES[role]
    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    email = f"{name.lower().replace(' ', '.')}{idx}@example.com"
    years = rng.randint(1, 9)
    n_core = rng.randint(max(4, len(profile["core_skills"]) - 3), len(profile["core_skills"]))
    n_bonus = rng.randint(2, min(5, len(profile["bonus_skills"])))
    skills = rng.sample(profile["core_skills"], n_core) + rng.sample(profile["bonus_skills"], n_bonus)
    # Mix 1-2 cross-domain skills occasionally to reflect real-world multidisciplinary resumes
    if rng.random() < 0.35:
        adjacent_role = rng.choice([r for r in ROLE_PROFILES if r != role])
        skills.extend(rng.sample(ROLE_PROFILES[adjacent_role]["core_skills"], 2))
    skills = list(dict.fromkeys(skills))
    rng.shuffle(skills)

    title = rng.choice(profile["titles"])
    if rng.random() < 0.25:
        title = "Senior Technical Specialist" if years >= 5 else "Associate Engineer"
    degree = rng.choice(profile["degrees"])
    comp1, comp2 = rng.sample(COMPANIES, 2)
    end_year = 2026
    mid_year = max(2016, end_year - max(1, years // 2))
    start_year = max(2014, end_year - years)

    bullets = _format_bullets(profile["bullets"], rng)
    text = (
        f"{name}\n"
        f"{email} | https://github.com/{name.lower().replace(' ', '')} | https://linkedin.com/in/{name.lower().replace(' ', '')}\n\n"
        f"Summary\n"
        f"{title} with {years}+ years of experience building reliable solutions using {', '.join(skills[:5])}.\n\n"
        f"Skills\n"
        f"{', '.join(skills)}\n\n"
        f"Experience\n"
        f"{title}, {comp1} ({mid_year} - Present)\n"
        f"- {bullets[0]}\n"
        f"- {bullets[1]}\n\n"
        f"Engineer / Analyst, {comp2} ({start_year} - {mid_year})\n"
        f"- {bullets[2]}\n"
        f"- {bullets[3]}\n\n"
        f"Education\n"
        f"{degree}, State University\n"
    )
    return {
        "resume_id": f"RES_{idx:04d}",
        "category": role,
        "years_experience": years,
        "education": degree,
        "skills_list": ", ".join(skills),
        "resume_text": text,
    }


def generate_jd_record(role: str, idx: int, rng: random.Random) -> dict[str, object]:
    """Synthesize a realistic job description for a given category."""
    profile = ROLE_PROFILES[role]
    title = rng.choice(profile["titles"])
    company = rng.choice(COMPANIES)
    req_years = rng.randint(1, 6)
    req_core = rng.sample(profile["core_skills"], rng.randint(4, len(profile["core_skills"])))
    req_bonus = rng.sample(profile["bonus_skills"], rng.randint(2, 4))
    all_req = req_core + req_bonus
    degree = rng.choice(profile["degrees"])

    jd_text = (
        f"Job Title: {title}\n"
        f"Company: {company}\n"
        f"Experience Required: {req_years}+ years\n\n"
        f"About the Role\n"
        f"We are hiring a {title} to design, build, and scale high-impact initiatives in our {role} team.\n\n"
        f"Required Qualifications\n"
        f"- {req_years}+ years of hands-on industry experience in {role}.\n"
        f"- Strong proficiency in {', '.join(req_core)}.\n"
        f"- {degree} or equivalent practical experience.\n\n"
        f"Preferred Skills\n"
        f"- Experience with {', '.join(req_bonus)}.\n"
        f"- Clear communication, ownership, and collaborative engineering mindset.\n"
    )
    return {
        "jd_id": f"JD_{idx:04d}",
        "category": role,
        "required_years": req_years,
        "required_skills": ", ".join(all_req),
        "jd_text": jd_text,
    }


def _compute_synthetic_fit_label(
    res_row: dict,
    jd_row: dict,
    rng: random.Random,
) -> float:
    """Create realistic target fit scores (0-100) from role alignment, skills, and experience."""
    res_skills = {s.strip() for s in str(res_row["skills_list"]).split(",") if s.strip()}
    jd_skills = {s.strip() for s in str(jd_row["required_skills"]).split(",") if s.strip()}
    overlap = len(res_skills & jd_skills) / max(1, len(jd_skills))

    same_role = 1.0 if res_row["category"] == jd_row["category"] else 0.0
    exp_diff = float(res_row["years_experience"]) - float(jd_row["required_years"])
    exp_score = 1.0 if exp_diff >= 0 else max(0.0, 1.0 + exp_diff * 0.18)

    raw_score = 100.0 * (0.48 * overlap + 0.34 * same_role + 0.18 * exp_score)
    noisy = raw_score + rng.gauss(0.0, 2.5)
    return round(max(5.0, min(98.0, noisy)), 2)


def _write_simple_pdf(text: str, output_path: Path) -> None:
    """Write a valid single-page PDF 1.4 document with selectable ASCII text."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    content_lines = ["BT", "/F1 10 Tf", "50 760 Td", "13 TL"]
    for line in lines[:52]:
        safe = (
            line.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        content_lines.append(f"({safe[:92]}) Tj T*")
    content_lines.append("ET")
    stream_bytes = "\n".join(content_lines).encode("ascii")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(pdf))


def prepare_datasets(
    base_dir: Optional[Path] = None,
    resumes_per_role: int = 55,
    jds_per_role: int = 20,
    num_pairs: int = 960,
    seed: int = 42,
) -> dict[str, Path]:
    """Build or load raw resumes, JDs, labeled pairs, and 10 sample PDF resumes."""
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    sample_dir = root / "data" / "samples"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    roles = list(ROLE_PROFILES.keys())

    resumes: list[dict] = []
    idx = 1
    for role in roles:
        for _ in range(resumes_per_role):
            resumes.append(generate_resume_record(role, idx, rng))
            idx += 1

    jds: list[dict] = []
    j_idx = 1
    for role in roles:
        for _ in range(jds_per_role):
            jds.append(generate_jd_record(role, j_idx, rng))
            j_idx += 1

    resumes_df = pd.DataFrame(resumes)
    jds_df = pd.DataFrame(jds)

    resumes_path = raw_dir / "resumes.csv"
    jds_path = raw_dir / "job_descriptions.csv"
    resumes_df.to_csv(resumes_path, index=False)
    jds_df.to_csv(jds_path, index=False)

    # Create balanced positive (same-role) and negative/partial (cross-role) pairs
    jds_by_role = {role: [j for j in jds if j["category"] == role] for role in roles}
    pairs: list[dict] = []
    for p_idx in range(num_pairs):
        res = rng.choice(resumes)
        is_same_role = p_idx % 2 == 0
        if is_same_role:
            jd = rng.choice(jds_by_role[res["category"]])
        else:
            other_roles = [r for r in roles if r != res["category"]]
            jd = rng.choice(jds_by_role[rng.choice(other_roles)])

        fit_score = _compute_synthetic_fit_label(res, jd, rng)
        pairs.append(
            {
                "pair_id": f"PAIR_{p_idx + 1:04d}",
                "resume_id": res["resume_id"],
                "jd_id": jd["jd_id"],
                "resume_category": res["category"],
                "jd_category": jd["category"],
                "same_category": int(res["category"] == jd["category"]),
                "resume_text": res["resume_text"],
                "jd_text": jd["jd_text"],
                "fit_score": fit_score,
            }
        )

    pairs_df = pd.DataFrame(pairs)
    pairs_path = proc_dir / "resume_job_pairs.csv"
    pairs_df.to_csv(pairs_path, index=False)

    # Write 10 sample PDF resumes (covering all 8 roles + 2 extras) for real PDF testing
    sample_resumes = []
    for s_idx, role in enumerate((roles + roles[:2])[:10], start=1):
        rec = generate_resume_record(role, 9000 + s_idx, rng)
        slug = role.lower().replace(" ", "_").replace("&", "and")
        pdf_path = sample_dir / f"sample_{s_idx:02d}_{slug}.pdf"
        _write_simple_pdf(str(rec["resume_text"]), pdf_path)
        sample_resumes.append(
            {
                "file": pdf_path.name,
                "category": role,
                "resume_text": rec["resume_text"],
            }
        )

    sample_jds = [generate_jd_record(role, 9000 + i, rng) for i, role in enumerate(roles, start=1)]
    (sample_dir / "sample_jds.json").write_text(json.dumps(sample_jds, indent=2), encoding="utf-8")
    (sample_dir / "sample_resumes.json").write_text(json.dumps(sample_resumes, indent=2), encoding="utf-8")

    return {
        "resumes_csv": resumes_path,
        "jds_csv": jds_path,
        "pairs_csv": pairs_path,
        "samples_dir": sample_dir,
    }


if __name__ == "__main__":
    paths = prepare_datasets()
    for name, p in paths.items():
        print(f"{name}: {p}")
