from typing import Any
from src.indexer import load_index


def get_index(processed_dir: str = "data/processed") -> Any:
    """Load the BM25S index, chunks, and tokenizer
    """
    return load_index(processed_dir)


def retriever_search(
    query: str,
    k: int = 5,
    processed_dir: str = "data/processed",
    bm25: Any = None,
    chunks: Any = None,
    tokenizer: Any = None,
) -> list[dict[str, Any]]:
    """Return the top-k relevant source locations
    """

    if not query or not query.strip() or k <= 0:
        return []

    if bm25 is None or chunks is None or tokenizer is None:
        bm25, chunks, tokenizer = load_index(processed_dir)

    if not chunks:
        return []

    query_tokens = tokenizer.tokenize(
        [query],
        update_vocab=False,
        return_as="tuple",
        show_progress=False
    )

    top_k = min(k, len(chunks))

    doc_ids, _ = bm25.retrieve(
        query_tokens,
        k=top_k,
    )

    results: list[dict] = []

    for idx in doc_ids[0]:
        chunk = chunks[int(idx)]
        results.append({
            "file_path": chunk["file_path"],
            "first_character_index": chunk["first_character_index"],
            "last_character_index": chunk["last_character_index"],
            "content": chunk["content"]
        })

    return results


def to_minimal_sources(results: list) -> list[dict[str, Any]]:
    """Return only the source fields required by the evaluation
    without the content
    """

    return [
        {
            "file_path": result["file_path"],
            "first_character_index": result["first_character_index"],
            "last_character_index": result["last_character_index"],
        }
        for result in results
    ]
