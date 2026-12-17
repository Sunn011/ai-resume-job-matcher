"""Generative AI feedback generator using Anthropic/OpenAI APIs with safe fallback."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

MAX_INPUT_CHARS = 6000


@dataclass
class FeedbackResult:
    """Structured resume improvement feedback."""

    top_improvements: list[str] = field(default_factory=list)
    rewritten_summary: str = ""
    suggested_keywords: list[str] = field(default_factory=list)
    provider: str = "local_heuristic"
    note: str = ""


def _truncate(text: str, limit: int = MAX_INPUT_CHARS) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def _build_prompt(
    resume_text: str,
    jd_text: str,
    missing_skills: list[str],
    matched_skills: list[str],
    match_score: float,
    predicted_role: str,
) -> str:
    return f"""You are a senior technical recruiter and ATS resume coach.
Analyze the candidate resume against the target job description and return ONLY valid JSON with these exact keys:
- "top_improvements": array of 5 concise, high-impact, specific improvements (mentioning concrete skills/metrics to add or clarify)
- "rewritten_summary": a tailored 3-4 sentence professional summary optimized for this target role (no fabricated employers or fake credentials)
- "suggested_keywords": array of 8-12 relevant ATS keywords/phrases from the job description to incorporate naturally

Context:
- Predicted Resume Category: {predicted_role}
- Current Match Score: {match_score:.1f}/100
- Matched Skills: {", ".join(matched_skills[:20]) or "None detected"}
- Missing Skills: {", ".join(missing_skills[:20]) or "None"}

Resume:
\"\"\"
{_truncate(resume_text)}
\"\"\"

Job Description:
\"\"\"
{_truncate(jd_text)}
\"\"\"
"""


def _parse_json_response(raw_text: str) -> dict:
    """Extract and parse JSON from an LLM response, stripping optional code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def _call_anthropic(prompt: str, api_key: str, model: Optional[str] = None) -> dict:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    model_name = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
    message = client.messages.create(
        model=model_name,
        max_tokens=900,
        temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
    )
    text_parts = [block.text for block in message.content if hasattr(block, "text")]
    return _parse_json_response("\n".join(text_parts))


def _call_openai(prompt: str, api_key: str, model: Optional[str] = None) -> dict:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model_name,
        temperature=0.3,
        max_tokens=900,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You return strictly valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )
    content = response.choices[0].message.content or "{}"
    return _parse_json_response(content)


def _heuristic_feedback(
    resume_text: str,
    jd_text: str,
    missing_skills: list[str],
    matched_skills: list[str],
    match_score: float,
    predicted_role: str,
    note: str = "",
) -> FeedbackResult:
    """Deterministic NLP fallback when no external LLM API key is configured."""
    improvements: list[str] = []

    if missing_skills:
        top_missing = ", ".join(missing_skills[:5])
        improvements.append(
            f"Address key technical skill gaps requested in the JD ({top_missing}) by adding relevant project bullets or coursework where you have hands-on experience."
        )
    else:
        improvements.append(
            "Your technical keyword coverage is strong; emphasize production scale, latency, or business impact metrics on your top 3 bullets."
        )

    if not re.search(r"\d+%|\$\d+|\d+x|\b\d{2,}\b", resume_text or ""):
        improvements.append(
            "Quantify impact in your experience bullets (e.g., 'reduced inference latency by 32%', 'improved F1-score from 0.78 to 0.89', or 'served 50K+ users')."
        )
    else:
        improvements.append(
            "Move your strongest quantified achievements to the first bullet under each role so recruiters see measurable outcomes in the first 6 seconds."
        )

    if match_score < 65:
        improvements.append(
            f"Align your resume headline and summary directly with the target JD terminology—semantic overlap is currently {match_score:.0f}/100."
        )
    else:
        improvements.append(
            "Mirror exact phrasing from the job description's core responsibilities in your top experience section to strengthen ATS ranking."
        )

    if "github" not in (resume_text or "").lower() and "portfolio" not in (resume_text or "").lower():
        improvements.append(
            "Add clickable links to GitHub repositories, live demos, or technical write-ups demonstrating your end-to-end engineering workflow."
        )
    else:
        improvements.append(
            "Ensure each featured project lists the tech stack, dataset/architecture choice, evaluation metric, and deployment target."
        )

    improvements.append(
        "Keep formatting ATS-friendly: single-column layout, standard section headers (Summary, Skills, Experience, Projects, Education), and concise 1-2 line bullets."
    )

    strengths_str = ", ".join(matched_skills[:5]) if matched_skills else "software & analytical problem-solving"
    focus_str = ", ".join(missing_skills[:3]) if missing_skills else "scalable production systems"
    rewritten_summary = (
        f"Results-driven {predicted_role} with hands-on experience in {strengths_str}. "
        f"Proven track record building, evaluating, and deploying end-to-end solutions with measurable performance gains. "
        f"Excited to contribute immediately to this role by combining strong engineering fundamentals with {focus_str}."
    )

    suggested_keywords = list(dict.fromkeys(missing_skills[:8] + matched_skills[:4]))
    if not suggested_keywords:
        suggested_keywords = ["python", "machine learning", "nlp", "api design", "testing", "deployment"]

    return FeedbackResult(
        top_improvements=improvements[:5],
        rewritten_summary=rewritten_summary,
        suggested_keywords=suggested_keywords[:12],
        provider="local_heuristic",
        note=note or "Generated via local NLP heuristic analyzer (add an Anthropic or OpenAI API key in .env or sidebar for LLM-tailored rewrites).",
    )


def generate_feedback(
    resume_text: str,
    jd_text: str,
    missing_skills: list[str],
    matched_skills: list[str],
    match_score: float,
    predicted_role: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
) -> FeedbackResult:
    """Generate structured resume feedback via LLM API, falling back safely if unavailable."""
    chosen_provider = (provider or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    anthropic_key = api_key if chosen_provider == "anthropic" and api_key else os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = api_key if chosen_provider == "openai" and api_key else os.getenv("OPENAI_API_KEY", "").strip()

    if chosen_provider == "auto":
        if anthropic_key:
            chosen_provider = "anthropic"
        elif openai_key:
            chosen_provider = "openai"
        elif api_key:
            chosen_provider = "anthropic" if api_key.startswith("sk-ant-") else "openai"
            if chosen_provider == "anthropic":
                anthropic_key = api_key
            else:
                openai_key = api_key

    prompt = _build_prompt(
        resume_text=resume_text,
        jd_text=jd_text,
        missing_skills=missing_skills,
        matched_skills=matched_skills,
        match_score=match_score,
        predicted_role=predicted_role,
    )

    if chosen_provider == "anthropic" and anthropic_key:
        try:
            payload = _call_anthropic(prompt, anthropic_key)
            return FeedbackResult(
                top_improvements=[str(x) for x in payload.get("top_improvements", [])][:5],
                rewritten_summary=str(payload.get("rewritten_summary", "")).strip(),
                suggested_keywords=[str(x) for x in payload.get("suggested_keywords", [])][:12],
                provider="anthropic",
                note="Generated with Anthropic Claude API.",
            )
        except Exception as exc:
            return _heuristic_feedback(
                resume_text,
                jd_text,
                missing_skills,
                matched_skills,
                match_score,
                predicted_role,
                note=f"Anthropic API unavailable ({exc}); used local heuristic fallback.",
            )

    if chosen_provider == "openai" and openai_key:
        try:
            payload = _call_openai(prompt, openai_key)
            return FeedbackResult(
                top_improvements=[str(x) for x in payload.get("top_improvements", [])][:5],
                rewritten_summary=str(payload.get("rewritten_summary", "")).strip(),
                suggested_keywords=[str(x) for x in payload.get("suggested_keywords", [])][:12],
                provider="openai",
                note="Generated with OpenAI API.",
            )
        except Exception as exc:
            return _heuristic_feedback(
                resume_text,
                jd_text,
                missing_skills,
                matched_skills,
                match_score,
                predicted_role,
                note=f"OpenAI API unavailable ({exc}); used local heuristic fallback.",
            )

    return _heuristic_feedback(
        resume_text,
        jd_text,
        missing_skills,
        matched_skills,
        match_score,
        predicted_role,
    )
