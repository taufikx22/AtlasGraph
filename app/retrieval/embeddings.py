"""Embedding provider abstraction: local SentenceTransformers, fixed-dim TF-IDF, and NVIDIA NIM."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")


class Embedder(Protocol):
    dim: int
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


def _tokenize(text: str) -> list[str]:
    words = TOKEN_RE.findall(text.lower())
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


class SentenceTransformerEmbedder:
    """Dense neural embeddings (all-MiniLM-L6-v2, 384-d)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", *, local_only: bool = True) -> None:
        if local_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, local_files_only=local_only)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class TfidfEmbedder:
    """Deterministic unigram+bigram TF-IDF embedder for zero-cost offline CI/local runs."""

    def __init__(self, max_features: int = 1024, fixed_dim: int | None = None) -> None:
        self.name = "local-tfidf"
        self.max_features = fixed_dim if fixed_dim is not None else max_features
        self.fixed_dim = fixed_dim
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.dim = self.max_features

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for t in texts:
            for tok in set(_tokenize(t)):
                df[tok] += 1
        most_common = [tok for tok, _ in df.most_common(self.max_features)]
        self.vocab = {tok: i for i, tok in enumerate(most_common)}
        n = max(1, len(texts))
        idf = np.zeros(len(self.vocab), dtype=np.float32)
        for tok, idx in self.vocab.items():
            idf[idx] = math.log((1.0 + n) / (1.0 + df[tok])) + 1.0
        self.idf = idf
        self.dim = self.fixed_dim if self.fixed_dim is not None else max(1, len(self.vocab))

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            counts = Counter(_tokenize(text))
            for tok, cnt in counts.items():
                idx = self.vocab.get(tok)
                if idx is not None and idx < self.dim:
                    mat[r, idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
            "dim": self.dim,
            "fixed_dim": self.fixed_dim,
            "max_features": self.max_features,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path: Path) -> bool:
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        self.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        self.idf = np.asarray(data["idf"], dtype=np.float32)
        self.dim = int(data["dim"])
        self.fixed_dim = data.get("fixed_dim")
        self.max_features = int(data.get("max_features", self.dim))
        return True


class NvidiaEmbedder:
    """NVIDIA NIM OpenAI-compatible embeddings client (uses NVIDIA_API_KEY)."""

    def __init__(
        self,
        model_name: str = "nvidia/llama-3.2-nv-embedqa-1b-v1",
        *,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        dim: int = 2048,
        timeout: float = 30.0,
    ) -> None:
        api_key = os.getenv("NVIDIA_API_KEY", "")
        if not api_key:
            raise RuntimeError("NVIDIA_API_KEY is not set")
        self.name = f"nvidia:{model_name}"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.dim = dim
        self._timeout = timeout

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str], *, input_type: str = "passage") -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "AtlasGraph/0.1",
        }
        payload = {
            "model": self.model_name,
            "input": texts,
            "input_type": input_type,
            "encoding_format": "float",
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        vectors = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
        arr = np.asarray(vectors, dtype=np.float32)
        self.dim = int(arr.shape[1])
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


def build_embedder(
    provider: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    *,
    fixed_dim: int | None = None,
    nvidia_embed_model: str = "nvidia/llama-3.2-nv-embedqa-1b-v1",
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1",
) -> Embedder:
    if provider == "st_minilm":
        try:
            return SentenceTransformerEmbedder(model_name=model_name, local_only=True)
        except Exception:
            try:
                return SentenceTransformerEmbedder(model_name=model_name, local_only=False)
            except Exception:
                return TfidfEmbedder(fixed_dim=fixed_dim)
    if provider == "nvidia" and os.getenv("NVIDIA_API_KEY"):
        return NvidiaEmbedder(
            model_name=nvidia_embed_model,
            base_url=nvidia_base_url,
            dim=fixed_dim or 384,
        )
    return TfidfEmbedder(fixed_dim=fixed_dim)
