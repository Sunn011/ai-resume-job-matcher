"""Sentence-BERT semantic embedding engine and similarity scoring."""

from __future__ import annotations

import logging
from typing import Iterable, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

_MODEL_CACHE: dict[str, object] = {}


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME):
    """Lazily load and cache a SentenceTransformer model."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)
    _MODEL_CACHE[model_name] = model
    return model


class SemanticMatcher:
    """Computes dense Sentence-BERT embeddings and cosine similarities."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.allow_fallback = allow_fallback
        self.backend_name = f"sbert:{model_name}"
        self._model = None
        self._fallback_vectorizer: Optional[TfidfVectorizer] = None

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        try:
            self._model = get_embedding_model(self.model_name)
            self.backend_name = f"sbert:{self.model_name}"
            return True
        except Exception as exc:
            logger.warning("Could not load SentenceTransformer '%s': %s", self.model_name, exc)
            if not self.allow_fallback:
                raise
            self.backend_name = "fallback:char_tfidf"
            if self._fallback_vectorizer is None:
                self._fallback_vectorizer = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=4096,
                )
            return False

    def encode(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        """Encode texts into L2-normalized embedding vectors."""
        text_list = [t if t and t.strip() else " " for t in texts]
        if not text_list:
            return np.zeros((0, 384), dtype=np.float32)

        if self._ensure_model():
            embeddings = self._model.encode(
                text_list,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(embeddings, dtype=np.float32)

        # Offline fallback only when SBERT model weights cannot be loaded
        matrix = self._fallback_vectorizer.fit_transform(text_list).toarray().astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def similarity(self, text_a: str, text_b: str) -> float:
        """Return cosine similarity in [0.0, 1.0] between two texts."""
        if not text_a or not text_a.strip() or not text_b or not text_b.strip():
            return 0.0
        vecs = self.encode([text_a, text_b])
        cos = float(np.dot(vecs[0], vecs[1]))
        return float(np.clip(cos, 0.0, 1.0))

    def batch_pair_similarity(
        self,
        resumes: list[str],
        jds: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Compute pairwise cosine similarity for aligned lists of resumes and JDs."""
        if len(resumes) != len(jds):
            raise ValueError("resumes and jds must have the same length.")
        if not resumes:
            return np.zeros(0, dtype=np.float32)

        if self._ensure_model():
            res_vecs = self.encode(resumes, batch_size=batch_size)
            jd_vecs = self.encode(jds, batch_size=batch_size)
        else:
            all_vecs = self.encode(resumes + jds, batch_size=batch_size)
            res_vecs = all_vecs[: len(resumes)]
            jd_vecs = all_vecs[len(resumes) :]

        sims = np.sum(res_vecs * jd_vecs, axis=1)
        return np.clip(sims, 0.0, 1.0)

    def section_similarities(
        self,
        sections: dict[str, str],
        jd_text: str,
    ) -> dict[str, float]:
        """Score how strongly each detected resume section aligns with the JD."""
        if not sections or not jd_text.strip():
            return {}
        valid = {k: v for k, v in sections.items() if v and len(v.strip()) > 20}
        if not valid:
            return {}

        keys = list(valid.keys())
        texts = [valid[k] for k in keys]
        if self._ensure_model():
            sec_vecs = self.encode(texts)
            jd_vec = self.encode([jd_text])[0]
            scores = sec_vecs @ jd_vec
        else:
            all_vecs = self.encode(texts + [jd_text])
            sec_vecs = all_vecs[:-1]
            jd_vec = all_vecs[-1]
            scores = sec_vecs @ jd_vec

        return {
            key: round(float(np.clip(score, 0.0, 1.0)), 4)
            for key, score in zip(keys, scores)
        }
