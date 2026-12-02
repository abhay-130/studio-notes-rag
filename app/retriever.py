"""Tenant-scoped hybrid retrieval, reciprocal-rank fusion, and reranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from app.chunker import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "which", "with",
}


def terms(text: str) -> list[str]:
    return [
        word for word in _TOKEN.findall(text.lower())
        if word not in _STOPWORDS
    ]


def hashed_embedding(text: str, dimensions: int = 768) -> tuple[float, ...]:
    """Create a deterministic feature-hash vector for offline/demo retrieval."""
    vector = [0.0] * dimensions
    tokens = terms(text)
    features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    for feature in features:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % dimensions
        vector[index] += 1.0 if (value >> 8) & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return tuple(vector)


def cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions must match")
    return sum(a * b for a, b in zip(left, right))


@dataclass(frozen=True)
class RankedChunk:
    chunk: Chunk
    score: float
    dense_rank: int | None
    lexical_rank: int | None
    rrf_score: float


class HybridRetriever:
    """In-memory reference retriever mirroring pgvector + tsvector ranking."""

    def __init__(self, chunks: list[Chunk] | None = None, rrf_k: int = 60):
        if rrf_k < 1:
            raise ValueError("rrf_k must be positive")
        self.rrf_k = rrf_k
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, tuple[float, ...]] = {}
        self.add_chunks(chunks or [])

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
            self._embeddings[chunk.id] = hashed_embedding(chunk.content)

    def retrieve(
        self,
        query: str,
        workspace_id: str,
        top_k: int = 5,
    ) -> list[RankedChunk]:
        if top_k < 1:
            raise ValueError("top_k must be positive")

        # Filter before either retrieval stage: candidates never cross tenants.
        candidates = [
            chunk for chunk in self._chunks.values()
            if chunk.workspace_id == workspace_id
        ]
        if not candidates:
            return []

        query_vector = hashed_embedding(query)
        dense = sorted(
            candidates,
            key=lambda chunk: cosine_similarity(
                query_vector, self._embeddings[chunk.id]
            ),
            reverse=True,
        )

        query_terms = terms(query)
        document_terms = {chunk.id: terms(chunk.content) for chunk in candidates}
        document_frequency = Counter(
            term for term in set(query_terms)
            for chunk in candidates
            if term in set(document_terms[chunk.id])
        )
        average_length = sum(len(document_terms[c.id]) for c in candidates) / len(candidates)
        lexical_scores: dict[str, float] = {}
        for chunk in candidates:
            counts = Counter(document_terms[chunk.id])
            length = len(document_terms[chunk.id])
            score = 0.0
            for term in query_terms:
                frequency = counts[term]
                if not frequency:
                    continue
                inverse_frequency = math.log(
                    1 + (len(candidates) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                denominator = frequency + 1.2 * (
                    1 - 0.75 + 0.75 * length / max(average_length, 1)
                )
                score += inverse_frequency * frequency * 2.2 / denominator
            lexical_scores[chunk.id] = score

        lexical = sorted(
            candidates, key=lambda chunk: lexical_scores[chunk.id], reverse=True
        )
        dense_ranks = {chunk.id: rank for rank, chunk in enumerate(dense, 1)}
        lexical_ranks = {chunk.id: rank for rank, chunk in enumerate(lexical, 1)}
        lexical_positive = {
            chunk.id for chunk in candidates if lexical_scores[chunk.id] > 0
        }
        # Dense contributes a bounded candidate pool, while sparse contributes
        # only chunks with at least one lexical match.
        dense_pool = {chunk.id for chunk in dense[: max(top_k * 3, 10)]}
        fused: list[RankedChunk] = []
        for chunk in candidates:
            if chunk.id not in dense_pool and chunk.id not in lexical_positive:
                continue
            dense_rank = dense_ranks[chunk.id] if chunk.id in dense_pool else None
            lexical_rank = (
                lexical_ranks[chunk.id] if chunk.id in lexical_positive else None
            )
            rrf_score = 0.0
            if dense_rank is not None:
                rrf_score += 1 / (self.rrf_k + dense_rank)
            if lexical_rank is not None:
                rrf_score += 1 / (self.rrf_k + lexical_rank)
            fused.append(
                RankedChunk(
                    chunk=chunk,
                    score=rrf_score,
                    dense_rank=dense_rank,
                    lexical_rank=lexical_rank,
                    rrf_score=rrf_score,
                )
            )
        fused.sort(key=lambda result: result.rrf_score, reverse=True)

        # Lightweight cross-encoder proxy: lexical query-term overlap plus RRF.
        query_set = set(query_terms)
        reranked = sorted(
            fused,
            key=lambda result: (
                result.rrf_score
                + 0.02 * (
                    len(query_set & set(document_terms[result.chunk.id]))
                    / max(len(query_set), 1)
                )
            ),
            reverse=True,
        )
        return reranked[:top_k]


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Fuse ranked identifier lists using RRF's 1 / (k + rank) score."""
    if k < 1:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, identifier in enumerate(ranking, 1):
            scores[identifier] = scores.get(identifier, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
