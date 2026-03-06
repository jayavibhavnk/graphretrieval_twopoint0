"""
Embedding backends for MemWeave.

The local backend uses random-projection hashing seeded by token hashes,
giving stable, deterministic embeddings that capture lexical similarity
without any ML model. Plug in OpenAI or sentence-transformers for
production-grade semantic similarity.
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Sequence

import numpy as np


class BaseEmbedding(ABC):
    """Interface for embedding backends."""

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self.embed(t) for t in texts])

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def cosine_similarity_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Cosine similarity between a query vector and a matrix of vectors."""
        norms = np.linalg.norm(matrix, axis=1)
        query_norm = np.linalg.norm(query)
        mask = (norms > 0) & (query_norm > 0)
        scores = np.zeros(len(matrix))
        scores[mask] = matrix[mask] @ query / (norms[mask] * query_norm)
        return scores


_STOP_WORDS = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "shall should may might can could i me my we our you your he him his she her "
    "it its they them their this that these those am in on at to for of with by "
    "from and but or not no nor so if then else than too very just about above "
    "below between each few more most other some such only own same also how what "
    "which who whom when where why all any both here there again further once".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP_WORDS and len(t) > 1]


class LocalEmbedding(BaseEmbedding):
    """
    Deterministic local embeddings using token-seeded random projections.

    Each unique token maps to a fixed random vector (seeded by its hash).
    A document embedding is the TF-IDF-weighted sum of its token vectors,
    normalized to unit length. This captures lexical overlap and term
    importance without any neural network.
    """

    def __init__(self, dim: int = 384, idf_corpus: list[str] | None = None):
        self._dim = dim
        self._token_cache: dict[str, np.ndarray] = {}
        self._idf: dict[str, float] = {}
        self._doc_count = 0
        self._df: Counter[str] = Counter()

        if idf_corpus:
            self.fit_idf(idf_corpus)

    @property
    def dim(self) -> int:
        return self._dim

    def fit_idf(self, documents: list[str]) -> None:
        """Build IDF statistics from a corpus."""
        self._doc_count = len(documents)
        self._df = Counter()
        for doc in documents:
            tokens = set(_tokenize(doc))
            self._df.update(tokens)
        self._idf = {
            token: math.log((self._doc_count + 1) / (freq + 1)) + 1
            for token, freq in self._df.items()
        }

    def update_idf(self, text: str) -> None:
        """Incrementally update IDF with a new document."""
        self._doc_count += 1
        tokens = set(_tokenize(text))
        self._df.update(tokens)
        for token in tokens:
            self._idf[token] = math.log((self._doc_count + 1) / (self._df[token] + 1)) + 1

    def _token_vector(self, token: str) -> np.ndarray:
        if token not in self._token_cache:
            seed = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16)
            rng = np.random.RandomState(seed)
            vec = rng.randn(self._dim).astype(np.float32)
            vec /= np.linalg.norm(vec) + 1e-10
            self._token_cache[token] = vec
        return self._token_cache[token]

    def embed(self, text: str) -> np.ndarray:
        tokens = _tokenize(text)
        if not tokens:
            return np.zeros(self._dim, dtype=np.float32)

        tf = Counter(tokens)
        vec = np.zeros(self._dim, dtype=np.float32)
        for token, count in tf.items():
            weight = (1 + math.log(count)) * self._idf.get(token, 1.0)
            vec += weight * self._token_vector(token)

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI text-embedding-3-small backend (requires `openai` package)."""

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536):
        try:
            import openai
            self._client = openai.OpenAI()
        except ImportError:
            raise ImportError("Install openai: pip install openai")
        self._model = model
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> np.ndarray:
        resp = self._client.embeddings.create(input=[text], model=self._model)
        return np.array(resp.data[0].embedding, dtype=np.float32)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        resp = self._client.embeddings.create(input=list(texts), model=self._model)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)


class SentenceTransformerEmbedding(BaseEmbedding):
    """sentence-transformers backend for high-quality local embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
        except ImportError:
            raise ImportError("Install sentence-transformers: pip install sentence-transformers")
        self._dim = self._model.get_sentence_embedding_dimension()

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> np.ndarray:
        return self._model.encode(text, normalize_embeddings=True)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(list(texts), normalize_embeddings=True)


def create_embedding_backend(backend: str = "local", **kwargs) -> BaseEmbedding:
    """Factory for embedding backends."""
    if backend == "local":
        return LocalEmbedding(**kwargs)
    elif backend == "openai":
        return OpenAIEmbedding(**kwargs)
    elif backend == "sentence_transformers":
        return SentenceTransformerEmbedding(**kwargs)
    else:
        raise ValueError(f"Unknown embedding backend: {backend}")
