import re
import json
import math
import pickle
from tqdm import tqdm
from typing import Any
from pathlib import Path
from collections import Counter
from src.parser import parse_directory


class Tokenizer:
    """
    splits text into lowercase tokens expands snake_case and camelCase
    """

    def _tokenize_one(self, text: str) -> list[str]:
        result = []
        for tok in re.findall(r"[A-Za-z0-9_]+", text.lower()):
            if len(tok) <= 1:
                continue
            result.append(tok)
            parts = [p for p in tok.split("_") if len(p) > 1]
            if len(parts) > 1:
                result.extend(parts)

        for tok in re.findall(r"[A-Za-z0-9_]+", text):
            if not re.search(r"[a-z][A-Z]", tok):
                continue
            camel_parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).split()
            camel_parts = [p.lower() for p in camel_parts if len(p) > 1]
            if len(camel_parts) > 1:
                result.extend(camel_parts)

        return result

    def tokenize(
        self,
        documents: list[str],
        show_progress: bool = True,
    ) -> list[list[str]]:
        """Return a list of token lists, one per document."""
        iterable = (
            tqdm(documents, desc="Tokenizing corpus", unit="doc")
            if show_progress
            else documents
        )
        return [self._tokenize_one(doc) for doc in iterable]


class BM25:
    """BM25 retrieval (Robertson variant)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.N: int = 0
        self.avgdl: float = 0.0
        self.doc_freqs: list[Counter] = []
        self.df: Counter = Counter()
        self.doc_lens: list[int] = []
        self.inverted: dict[str, list[int]] = {}

    def index(self, corpus_tokens: list[list[str]]) -> None:
        """Build the BM25 index from a list of token lists."""
        self.N = len(corpus_tokens)
        self.doc_freqs = []
        self.df = Counter()
        self.doc_lens = []
        self.inverted = {}

        for doc_idx, tokens in enumerate(
            tqdm(corpus_tokens, desc="Build BM25 index", unit="doc")
        ):
            freq: Counter = Counter(tokens)
            self.doc_freqs.append(freq)
            self.doc_lens.append(len(tokens))
            for tok in freq:
                self.df[tok] += 1
                self.inverted.setdefault(tok, []).append(doc_idx)

        self.avgdl = sum(self.doc_lens) / self.N if self.N else 1.0

    def _idf(self, tok: str) -> float:
        df = self.df.get(tok, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def _score(self, tok: str, doc_idx: int) -> float:
        f = self.doc_freqs[doc_idx].get(tok, 0)
        if f == 0:
            return 0.0
        dl = self.doc_lens[doc_idx]
        denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        return self._idf(tok) * (f * (self.k1 + 1)) / denom

    def retrieve(self, query_tokens: list[str], k: int = 10) -> list[int]:
        """Return top-k doc indices for a single query token list."""
        scores: dict[int, float] = {}
        for tok in set(query_tokens):
            for doc_idx in self.inverted.get(tok, []):
                scores[doc_idx] = (
                    scores.get(doc_idx, 0.0) + self._score(tok, doc_idx)
                )
        return sorted(scores, key=lambda i: scores[i], reverse=True)[:k]

    def save(self, save_dir: Path) -> None:
        """Persist the index to disk."""
        path = Path(save_dir) / "bm25.pkl"
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, load_dir: str) -> "BM25":
        """Load a persisted index from disk."""
        path = Path(load_dir) / "bm25.pkl"
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.__dict__ = pickle.load(f)
        return obj


def build_index(
    raw_dir: Path,
    processed_dir: Path,
    max_chunk_size: int = 2000,
) -> None:
    """Parse files, build and save a BM25 index."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    print(f"Parsing files under {raw_dir} ...")
    chunks = parse_directory(raw_dir, max_chunk_size)
    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were generated :(")

    processed_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = processed_dir / "chunks.json"
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print(f"Chunks saved to {chunks_path}")

    tokenizer = Tokenizer()
    documents = [chunk["content"] for chunk in chunks]
    corpus_tokens = tokenizer.tokenize(documents)

    print("Building BM25 index...")
    bm25 = BM25()
    bm25.index(corpus_tokens)

    index_dir = processed_dir / "bm25s_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    bm25.save(index_dir)

    print(f"BM25 index saved to {index_dir}")
    print(f"Indexed {len(chunks)} chunks successfully :)")


def load_index(processed_dir: str = "data/processed") -> Any:
    """Load the BM25 index, chunks, and a fresh tokenizer."""
    index_dir = Path(processed_dir) / "bm25s_index"
    chunks_path = Path(processed_dir) / "chunks.json"

    for path in (index_dir, chunks_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Index not found: {path}. Run 'index' first :)"
            )

    print("Loading BM25 index...")
    bm25 = BM25.load(str(index_dir))

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)

    return bm25, chunks, Tokenizer()
