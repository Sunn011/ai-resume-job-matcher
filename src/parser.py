"""Resume and job description PDF parsing, cleaning, and metadata extraction."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Optional, Union

try:
    import pdfplumber
except ImportError:  # pragma: no cover - fallback when pdfplumber isn't installed
    pdfplumber = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None


STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "could",
        "did", "do", "does", "doing", "down", "during", "each", "few", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in",
        "into", "is", "it", "its", "itself", "just", "me", "more", "most",
        "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
        "only", "or", "other", "our", "ours", "ourselves", "out", "over",
        "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there",
        "these", "they", "this", "those", "through", "to", "too", "under",
        "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would",
        "you", "your", "yours", "yourself", "yourselves",
    }
)

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}\b")
EXPLICIT_YEARS_RE = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:years?|yrs?)(?:\s+of)?\s*(?:experience|exp)?",
    re.IGNORECASE,
)
DATE_RANGE_RE = re.compile(
    r"(19\d{2}|20\d{2})\s*[-–—to]+\s*(19\d{2}|20\d{2}|present|current|now)",
    re.IGNORECASE,
)

EDUCATION_PATTERNS: list[tuple[int, str, re.Pattern[str]]] = [
    (4, "PhD / Doctorate", re.compile(r"\b(ph\.?d\.?|doctorate|doctor of philosophy)\b", re.IGNORECASE)),
    (3, "Master's", re.compile(r"\b(m\.?s\.?|m\.?sc\.?|m\.?tech\.?|m\.?b\.?a\.?|master'?s?|master of)\b", re.IGNORECASE)),
    (2, "Bachelor's", re.compile(r"\b(b\.?s\.?|b\.?sc\.?|b\.?tech\.?|b\.?e\.?|bachelor'?s?|bachelor of)\b", re.IGNORECASE)),
    (1, "Associate / Diploma", re.compile(r"\b(associate'?s?|diploma)\b", re.IGNORECASE)),
]

SECTION_HEADERS = {
    "summary": re.compile(r"^\s*(?:professional\s+)?(?:summary|profile|objective|about)\s*:?\s*$", re.IGNORECASE),
    "skills": re.compile(r"^\s*(?:technical\s+)?(?:skills|competencies|tech\s+stack|tools)\s*:?\s*$", re.IGNORECASE),
    "experience": re.compile(r"^\s*(?:work\s+|professional\s+)?(?:experience|employment|career\s+history)\s*:?\s*$", re.IGNORECASE),
    "projects": re.compile(r"^\s*(?:key\s+|selected\s+)?projects\s*:?\s*$", re.IGNORECASE),
    "education": re.compile(r"^\s*(?:education|academic\s+background|certifications)\s*:?\s*$", re.IGNORECASE),
}

_SPACY_NLP = None
_SPACY_CHECKED = False


def _get_spacy_nlp():
    """Load spaCy English model once if installed; return None otherwise."""
    global _SPACY_NLP, _SPACY_CHECKED
    if _SPACY_CHECKED:
        return _SPACY_NLP
    _SPACY_CHECKED = True
    if spacy is None:
        return None
    try:
        if spacy.util.is_package("en_core_web_sm"):
            _SPACY_NLP = spacy.load("en_core_web_sm", disable=["parser"])
        else:
            _SPACY_NLP = spacy.blank("en")
    except Exception:
        _SPACY_NLP = None
    return _SPACY_NLP


@dataclass
class ParsedDocument:
    """Structured representation of a parsed resume or job description."""

    raw_text: str
    clean_text: str
    lemmatized_text: str
    skills: list[str] = field(default_factory=list)
    years_experience: float = 0.0
    education_level: int = 0
    education_labels: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)
    page_count: int = 1


def extract_text_from_pdf(
    pdf_source: Union[str, Path, bytes, BinaryIO],
) -> tuple[str, int]:
    """Extract plain text and page count from a PDF path, bytes, or stream."""
    raw_bytes: Optional[bytes] = None
    if isinstance(pdf_source, (str, Path)):
        path = Path(pdf_source)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        raw_bytes = path.read_bytes()
    elif isinstance(pdf_source, bytes):
        raw_bytes = pdf_source
    elif hasattr(pdf_source, "read"):
        pos = pdf_source.tell() if hasattr(pdf_source, "tell") else None
        raw_bytes = pdf_source.read()
        if pos is not None and hasattr(pdf_source, "seek"):
            pdf_source.seek(pos)
    else:
        raise TypeError(f"Unsupported PDF source type: {type(pdf_source).__name__}")

    if not raw_bytes:
        return "", 0

    if pdfplumber is not None:
        try:
            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
                text = "\n".join(pages).strip()
                if text:
                    return text, len(pdf.pages)
        except Exception:
            pass

    if PdfReader is not None:
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip(), len(reader.pages)

    raise RuntimeError("Neither pdfplumber nor pypdf is available to parse PDFs.")


def clean_text(text: str) -> str:
    """Lowercase text and strip URLs, emails, phone numbers, and extra noise."""
    if not text:
        return ""
    cleaned = URL_RE.sub(" ", text)
    cleaned = EMAIL_RE.sub(" ", cleaned)
    cleaned = PHONE_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    # Keep alphanumeric, +, #, ., /, -, and spaces so skills like C++, C#, CI/CD, Node.js survive
    cleaned = re.sub(r"[^a-z0-9+#./\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _simple_lemmatize(token: str) -> str:
    """Lightweight suffix normalizer used when full spaCy model is unavailable."""
    if len(token) <= 4:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        stem = token[:-3]
        if stem.endswith(("at", "iz", "us")):
            return stem + "e"
        return stem
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def lemmatize_and_remove_stopwords(text: str) -> str:
    """Tokenize, remove stopwords, and lemmatize cleaned text."""
    if not text:
        return ""
    nlp = _get_spacy_nlp()
    if nlp is not None and nlp.has_pipe("lemmatizer"):
        doc = nlp(text[:100000])
        tokens = [
            tok.lemma_.lower()
            for tok in doc
            if not tok.is_stop and not tok.is_punct and tok.text.strip()
        ]
        return " ".join(tokens)

    raw_tokens = re.findall(r"[a-z0-9+#./-]+", text.lower())
    filtered = [
        _simple_lemmatize(tok)
        for tok in raw_tokens
        if tok not in STOPWORDS and len(tok) > 1
    ]
    return " ".join(filtered)


def extract_years_experience(text: str) -> float:
    """Estimate total years of experience from explicit mentions and date ranges."""
    if not text:
        return 0.0

    explicit_matches = [int(m.group(1)) for m in EXPLICIT_YEARS_RE.finditer(text)]
    explicit_years = max((y for y in explicit_matches if 0 < y <= 40), default=0)

    current_year = datetime.now().year
    intervals: list[tuple[int, int]] = []
    for match in DATE_RANGE_RE.finditer(text):
        start_y = int(match.group(1))
        end_raw = match.group(2).lower()
        end_y = current_year if end_raw in {"present", "current", "now"} else int(end_raw)
        if 1970 <= start_y <= end_y <= current_year + 1:
            intervals.append((start_y, end_y))

    merged_years = 0
    if intervals:
        intervals.sort()
        cur_start, cur_end = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_end:
                cur_end = max(cur_end, e)
            else:
                merged_years += max(1, cur_end - cur_start)
                cur_start, cur_end = s, e
        merged_years += max(1, cur_end - cur_start)

    return float(max(explicit_years, min(merged_years, 40)))


def extract_education(text: str) -> tuple[int, list[str]]:
    """Return highest education rank (0-4) and matched degree labels."""
    if not text:
        return 0, []
    highest = 0
    labels: list[str] = []
    for rank, label, pattern in EDUCATION_PATTERNS:
        if pattern.search(text):
            labels.append(label)
            highest = max(highest, rank)
    return highest, labels


def split_sections(text: str) -> dict[str, str]:
    """Heuristically split resume text into standard sections."""
    if not text:
        return {}
    sections: dict[str, list[str]] = {"general": []}
    current = "general"
    for line in text.splitlines():
        matched_section = None
        for sec_name, header_re in SECTION_HEADERS.items():
            if header_re.match(line):
                matched_section = sec_name
                break
        if matched_section:
            current = matched_section
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)

    return {
        k: "\n".join(v).strip()
        for k, v in sections.items()
        if "\n".join(v).strip()
    }


def parse_resume(
    source: Union[str, Path, bytes, BinaryIO],
    is_pdf: Optional[bool] = None,
) -> ParsedDocument:
    """Parse a resume from a PDF path/bytes/stream or raw text into a ParsedDocument."""
    from src.skills import extract_skills

    page_count = 1
    if isinstance(source, Path):
        if source.suffix.lower() == ".pdf" or is_pdf:
            raw_text, page_count = extract_text_from_pdf(source)
        else:
            raw_text = source.read_text(encoding="utf-8", errors="ignore")
    elif isinstance(source, bytes):
        if is_pdf or source[:4] == b"%PDF":
            raw_text, page_count = extract_text_from_pdf(source)
        else:
            raw_text = source.decode("utf-8", errors="ignore")
    elif hasattr(source, "read"):
        raw_text, page_count = extract_text_from_pdf(source)
    elif isinstance(source, str):
        maybe_path = Path(source)
        if is_pdf or (len(source) < 260 and "\n" not in source and maybe_path.suffix.lower() == ".pdf" and maybe_path.exists()):
            raw_text, page_count = extract_text_from_pdf(maybe_path)
        elif len(source) < 260 and "\n" not in source and maybe_path.exists() and maybe_path.is_file():
            raw_text = maybe_path.read_text(encoding="utf-8", errors="ignore")
        else:
            raw_text = source
    else:
        raise TypeError(f"Unsupported input type: {type(source).__name__}")

    emails = EMAIL_RE.findall(raw_text)
    urls = URL_RE.findall(raw_text)
    cleaned = clean_text(raw_text)
    lemmatized = lemmatize_and_remove_stopwords(cleaned)
    skills = extract_skills(raw_text)
    years_exp = extract_years_experience(raw_text)
    edu_level, edu_labels = extract_education(raw_text)
    sections = split_sections(raw_text)

    return ParsedDocument(
        raw_text=raw_text,
        clean_text=cleaned,
        lemmatized_text=lemmatized,
        skills=skills,
        years_experience=years_exp,
        education_level=edu_level,
        education_labels=edu_labels,
        emails=emails,
        urls=urls,
        sections=sections,
        page_count=page_count,
    )
