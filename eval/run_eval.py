"""Evaluate retrieval against the labelled studio-notes golden set."""

from __future__ import annotations

import json
from pathlib import Path

from app.chunker import Chunk, estimate_tokens
from app.main import SEED_DOCUMENTS
from app.retriever import HybridRetriever, cosine_similarity, hashed_embedding
from app.chunker import chunk_markdown

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_SET = ROOT / "eval" / "golden_set.json"


def _seed_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in SEED_DOCUMENTS:
        chunks.extend(
            chunk_markdown(
                document["markdown"],
                document["doc_title"],
                document["workspace_id"],
            )
        )
    return chunks


def _fixed_size_chunks(chunks: list[Chunk], size: int = 80, stride: int = 60):
    """Make boundary-agnostic windows while tracking their source chunk labels."""
    windows: list[tuple[Chunk, set[str]]] = []
    by_workspace: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_workspace.setdefault(chunk.workspace_id, []).append(chunk)

    for workspace_id, workspace_chunks in by_workspace.items():
        words: list[str] = []
        labels: list[str] = []
        for chunk in workspace_chunks:
            body_words = chunk.content.split()
            words.extend(body_words)
            labels.extend([chunk.id] * len(body_words))
        for start in range(0, len(words), stride):
            window_words = words[start : start + size]
            if not window_words:
                continue
            source_ids = set(labels[start : start + size])
            sample = next(c for c in workspace_chunks if c.id in source_ids)
            fixed = Chunk(
                id=f"fixed_{workspace_id}_{start}",
                workspace_id=workspace_id,
                doc_title=sample.doc_title,
                section_heading="Fixed-size window",
                content=" ".join(window_words),
                token_estimate=estimate_tokens(" ".join(window_words)),
            )
            windows.append((fixed, source_ids))
            if start + size >= len(words):
                break
    return windows


def _reciprocal_rank(relevant_ranks: list[int]) -> float:
    return 1 / min(relevant_ranks) if relevant_ranks else 0.0


def _metrics(ranked_ids: list[list[str]], labels: list[set[str]]) -> dict[str, float]:
    recall_at_3 = 0.0
    reciprocal_ranks = 0.0
    for ranking, relevant in zip(ranked_ids, labels):
        hits = [rank for rank, identifier in enumerate(ranking, 1) if identifier in relevant]
        recall_at_3 += float(any(rank <= 3 for rank in hits))
        reciprocal_ranks += _reciprocal_rank(hits)
    count = max(len(labels), 1)
    return {
        "Recall@3": recall_at_3 / count,
        "MRR": reciprocal_ranks / count,
    }


def _dense_retrieve(
    query: str, workspace_id: str, chunks: list[Chunk], top_k: int
) -> list[Chunk]:
    query_vector = hashed_embedding(query)
    tenant_chunks = [chunk for chunk in chunks if chunk.workspace_id == workspace_id]
    return sorted(
        tenant_chunks,
        key=lambda chunk: cosine_similarity(
            query_vector, hashed_embedding(chunk.content)
        ),
        reverse=True,
    )[:top_k]


def run_evaluation() -> dict[str, dict[str, float]]:
    examples = json.loads(GOLDEN_SET.read_text())
    source_chunks = _seed_chunks()
    hybrid = HybridRetriever(source_chunks)
    fixed_windows = _fixed_size_chunks(source_chunks, size=30, stride=30)
    fixed_chunks = [item[0] for item in fixed_windows]
    source_ids_by_fixed = {item.id: origin_ids for item, origin_ids in fixed_windows}
    hybrid_rankings: list[list[str]] = []
    fixed_rankings: list[list[str]] = []
    hybrid_labels: list[set[str]] = []
    fixed_labels: list[set[str]] = []
    source_by_workspace: dict[str, set[str]] = {}
    for chunk in source_chunks:
        source_by_workspace.setdefault(chunk.workspace_id, set()).add(chunk.id)

    for example in examples:
        workspace_id = example["workspace_id"]
        truth = set(example["ground_truth_chunk_ids"])
        if not truth <= source_by_workspace.get(workspace_id, set()):
            raise ValueError(f"Unknown or cross-tenant gold chunk in {example['id']}")
        hybrid_rankings.append([
            item.chunk.id
            for item in hybrid.retrieve(example["question"], workspace_id, top_k=10)
        ])
        fixed_results = _dense_retrieve(
            example["question"], workspace_id, fixed_chunks, top_k=10
        )
        fixed_rankings.append([chunk.id for chunk in fixed_results])
        hybrid_labels.append(truth)
        fixed_labels.append(
            {
                chunk.id
                for chunk in fixed_results
                if source_ids_by_fixed[chunk.id] & truth
            }
        )

    return {
        "Fixed-Size + Dense": _metrics(fixed_rankings, fixed_labels),
        "Structure-Aware + Hybrid RRF": _metrics(hybrid_rankings, hybrid_labels),
    }


def main() -> None:
    results = run_evaluation()
    print("| Retrieval strategy | Recall@3 | MRR |")
    print("|---|---:|---:|")
    for strategy, metrics in results.items():
        print(
            f"| {strategy} | {metrics['Recall@3']:.3f} | "
            f"{metrics['MRR']:.3f} |"
        )


if __name__ == "__main__":
    main()
