from typing import Any
from src.indexer import load_index


def retriever_search(
    query: str,
    k: int = 5,
    processed_dir: str = "data/processed",
    bm25: Any = None,
    chunks: Any = None,
    tokenizer: Any = None,
) -> list[dict[str, Any]]:
    """Return the top-k relevant source locations."""
    if not query or not query.strip() or k <= 0:
        return []

    if bm25 is None or chunks is None or tokenizer is None:
        bm25, chunks, tokenizer = load_index(processed_dir)

    if not chunks:
        return []

    query_tokens = tokenizer.tokenize([query], show_progress=False)[0]
    top_k = min(k, len(chunks))
    doc_ids = bm25.retrieve(query_tokens, k=top_k)

    return [
        {
            "file_path": chunks[idx]["file_path"],
            "first_character_index": chunks[idx]["first_character_index"],
            "last_character_index": chunks[idx]["last_character_index"],
            "content": chunks[idx]["content"],
        }
        for idx in doc_ids
    ]


def to_minimal_sources(results: list) -> list[dict[str, Any]]:
    """Strip content, keep only the source location fields."""
    return [
        {
            "file_path": r["file_path"],
            "first_character_index": r["first_character_index"],
            "last_character_index": r["last_character_index"],
        }
        for r in results
    ]
