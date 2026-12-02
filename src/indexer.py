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
    """Tokenizer Class"""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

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
        update_vocab: bool = True,
        return_as: str = "tuple",
        show_progress: bool = True,
    ) -> Any:
        iterable = tqdm(
            documents, desc="Tokenizing corpus", unit="doc"
        ) if show_progress else documents
        tokenized = [self._tokenize_one(doc) for doc in iterable]

        if update_vocab:
            for tokens in tokenized:
                for tok in tokens:
                    if tok not in self.vocab:
                        self.vocab[tok] = len(self.vocab)

        if return_as == "tuple":
            ids = [
                [self.vocab[t] for t in tokens if t in self.vocab]
                for tokens in tokenized
            ]
            return ids, self.vocab

        return tokenized

    def save_vocab(self, save_dir: str) -> None:
        path = Path(save_dir) / "vocab.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

    def load_vocab(self, save_dir: Path) -> None:
        path = save_dir / "vocab.json"
        with open(path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)


class BM25:
    """
    BM25 Algo
    """

    def __init__(
            self,
            method: str = "robertson",
            k1: float = 1.5,
            b: float = 0.75
    ):
        self.method = method
        self.k1 = k1
        self.b = b

        self.N: int = 0
        self.avgdl: float = 0.0
        self.doc_freqs: list[Counter] = []
        self.df: Counter = Counter()
        self.doc_lens: list[int] = []

    def index(self, corpus_tokens: Any) -> None:
        token_id_lists, _ = corpus_tokens

        self.N = len(token_id_lists)
        self.doc_freqs = []
        self.df = Counter()
        self.doc_lens = []

        for ids in tqdm(token_id_lists, desc="Build BM25 index", unit="doc"):
            freq = Counter(ids)
            self.doc_freqs.append(freq)
            self.doc_lens.append(len(ids))
            for tid in freq:
                self.df[tid] += 1

        self.avgdl = sum(self.doc_lens) / self.N if self.N else 1.0

    def _idf(self, tid: int) -> float:
        df = self.df.get(tid, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def _score(self, tid: int, doc_idx: int) -> float:
        f = self.doc_freqs[doc_idx].get(tid, 0)
        if f == 0:
            return 0.0
        dl = self.doc_lens[doc_idx]
        k1, b = self.k1, self.b
        denom = f + k1 * (1 - b + b * dl / self.avgdl)
        return self._idf(tid) * (f * (k1 + 1)) / denom

    def retrieve(
        self,
        query_tokens: Any,
        k: int = 10,
    ) -> Any:
        token_id_lists, _ = query_tokens
        all_results, all_scores = [], []

        for ids in token_id_lists:
            scores = [0.0] * self.N
            for tid in set(ids):
                if tid not in self.df:
                    continue
                for doc_idx in range(self.N):
                    s = self._score(tid, doc_idx)
                    if s:
                        scores[doc_idx] += s

            top_k = sorted(
                range(self.N), key=lambda i: scores[i], reverse=True
            )[:k]
            all_results.append(top_k)
            all_scores.append([scores[i] for i in top_k])

        return all_results, all_scores

    def save(self, save_dir: Path) -> None:
        path = Path(save_dir) / "bm25.pkl"
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, load_dir: str) -> Any:
        path = Path(load_dir) / "bm25.pkl"
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.__dict__ = pickle.load(f)
        return obj


def build_chunks(
    raw_dir: Path,
    processed_dir: Path,
    max_chunk_size: int = 2000,
) -> list:
    """Parse files and save chunks.json"""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    print(f"Parsing files under {raw_dir} ...")
    chunks = parse_directory(raw_dir, max_chunk_size)
    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were generated :(")

    chunks_path = processed_dir / "chunks.json"
    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Chunks saved to {chunks_path}")
    return chunks


def build_index(
    raw_dir: Path,
    processed_dir: Path,
    max_chunk_size: int = 2000,
) -> None:
    """Parse files, build a BM25 index"""

    chunks = build_chunks(raw_dir, processed_dir, max_chunk_size)
    tokenizer = Tokenizer()
    documents = [chunk["content"] for chunk in chunks]

    print("Tokenizing corpus ...")
    corpus_tokens = tokenizer.tokenize(
        documents,
        update_vocab=True,
        return_as="tuple",
    )

    print("Building BM25 index...")
    bm25 = BM25(method="robertson")
    bm25.index(corpus_tokens)

    index_dir = processed_dir / "bm25s_index"
    tokenizer_dir = processed_dir / "bm25s_tokenizer"

    index_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    bm25.save(index_dir)
    tokenizer.save_vocab(save_dir=str(tokenizer_dir))

    print(f"BM25S index saved to {index_dir}")
    print(f"Tokenizer vocabulary saved to {tokenizer_dir}")
    print(f"Indexed {len(chunks)} chunks successfully :)")


def load_index(processed_dir: str = "data/processed") -> Any:
    """Load the BM25 index, tokenizer vocabulary, and chunks"""
    index_dir = Path(processed_dir) / "bm25s_index"
    tokenizer_dir = Path(processed_dir) / "bm25s_tokenizer"
    chunks_path = Path(processed_dir) / "chunks.json"

    for path in (index_dir, tokenizer_dir, chunks_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Index not found: {path}, Run 'index' first :)"
            )

    print("Loading BM25 index...")
    bm25 = BM25.load(str(index_dir))

    print("Loading tokenizer vocabulary...")
    tokenizer = Tokenizer()
    tokenizer.load_vocab(tokenizer_dir)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks: list[dict] = json.load(f)

    return bm25, chunks, tokenizer
