import json
from typing import Any
from tqdm import tqdm
from pathlib import Path
from src.models import (
    RagDataset,
    AnsweredQuestion,
    MinimalSource,
    MinimalSearchResults,
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.indexer import load_index
from src.retriever import retriever_search, to_minimal_sources
from src.generator import Generator, build_prompt, load_source_content


def validate(query: str | None = None, k: int | None = None) -> None:
    if query is not None and not query.strip():
        print("Query is empty :(")
        exit(1)
    if k is not None and k <= 0:
        print("k must be >= 1 :(")
        exit(1)


def save(output: Any, directory: str, filename: str) -> None:
    save_dir = Path(directory)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_dir / filename
    out_file.write_text(output.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved to {out_file}")


class CLI:
    """Entry point for all RAG pipeline commands."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """Build the BM25 index under data/processed/."""
        from src.indexer import build_index

        try:
            build_index(
                Path("data/raw"),
                Path("data/processed"),
                max_chunk_size,
            )
            print("Completed, Index saved under data/processed/")
        except (FileNotFoundError, ValueError) as err:
            print(f"index Error: {err}")
            exit(1)

    def search(self, query: str, k: int = 5) -> None:
        """Print the top-k source locations for a single query."""
        validate(query, k)
        try:
            results = retriever_search(query, k)
            for r in to_minimal_sources(results):
                print(json.dumps(r, indent=2))
        except FileNotFoundError as err:
            print(f"search Error: {err}")
            exit(1)

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """
        Run search over a whole dataset and write
        the StudentSearchResults JSON :)
        """
        validate(k=k)
        dataset_path_check = Path(dataset_path)
        if not dataset_path_check.exists():
            print(f"search_dataset Dataset not found {dataset_path} :(")
            exit(1)

        try:
            with open(dataset_path_check, encoding="utf-8") as f:
                data = json.load(f)
            dataset = RagDataset.model_validate(data)
        except Exception as err:
            print(f"search_dataset Invalid dataset: {err}")
            exit(1)

        if not dataset.rag_questions:
            print("[search_dataset] No questions found in the dataset.")
            return

        try:
            bm25, chunks, tokenizer = load_index()
        except FileNotFoundError as err:
            print(f"[search_dataset] Error: {err}")
            exit(1)

        results: list[MinimalSearchResults] = []
        for question in tqdm(dataset.rag_questions, desc="Search", unit="q"):
            hits = retriever_search(
                question.question, k, bm25=bm25,
                chunks=chunks, tokenizer=tokenizer,
            )
            sources = [
                MinimalSource(**src) for src in to_minimal_sources(hits)
            ]
            results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources,
                )
            )

        save(
            StudentSearchResults(search_results=results, k=k),
            save_directory,
            dataset_path_check.name,
        )

    def answer(self, query: str, k: int = 5) -> None:
        """Answer a single query using retrieved context and the Qwen model."""
        validate(query, k)
        try:
            sources = retriever_search(query, k)
        except FileNotFoundError as err:
            print(f"answer Error: {err}")
            exit(1)
        print(Generator().generate(build_prompt(query, sources)))

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """
        Generate answers for every question
        in a StudentSearchResults JSON :)
        """
        path_check = Path(student_search_results_path)
        if not path_check.exists():
            print(
                f"answer_dataset File not found: {student_search_results_path}"
            )
            exit(1)

        try:
            with open(path_check, encoding="utf-8") as f:
                data = json.load(f)
            search_data = StudentSearchResults.model_validate(data)
        except Exception as err:
            print(f"answer_dataset Invalid input: {err}")
            exit(1)

        if not search_data.search_results:
            print("answer_dataset No search results found.")
            return

        generator = Generator()
        answers: list[MinimalAnswer] = []

        for result in tqdm(
            search_data.search_results, desc="Generating answers", unit="q"
        ):
            sources_dicts = [
                src.model_dump() for src in result.retrieved_sources
            ]
            enriched = [
                {**src, "content": load_source_content(src)}
                for src in sources_dicts
            ]
            prompt = build_prompt(result.question, enriched)
            answer_text = generator.generate(prompt)
            answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=answer_text,
                )
            )

        save(
            StudentSearchResultsAndAnswer(
                search_results=answers, k=search_data.k
            ),
            save_directory,
            path_check.name,
        )

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """
        Calculate recalls against AnsweredQuestions dataset
        """
        for p in (student_search_results_path, dataset_path):
            if not Path(p).exists():
                print(f"evaluate File not found: {p}")
                exit(1)

        try:
            with open(student_search_results_path, encoding="utf-8") as f:
                student_data = StudentSearchResults.model_validate(
                    json.load(f)
                )
            with open(dataset_path, encoding="utf-8") as f:
                gt_data = RagDataset.model_validate(json.load(f))
        except Exception as err:
            print(f"evaluate Load error: {err}")
            exit(1)

        gt_map = {
            q.question_id: q
            for q in gt_data.rag_questions
            if isinstance(q, AnsweredQuestion)
        }

        k = student_data.k
        cutoffs = sorted({1, 3, 5, k})

        # per-question recall at each cutoff
        recalls: dict[int, list[float]] = {c: [] for c in cutoffs}

        for result in student_data.search_results:
            gt = gt_map.get(result.question_id)
            if gt is None:
                continue
            if not gt.sources:
                continue

            for c in cutoffs:
                preds = result.retrieved_sources[:c]
                hit_count = 0
                for ref in gt.sources:
                    for pred in preds:
                        if pred.file_path != ref.file_path:
                            continue
                        overlap = max(
                            0,
                            min(
                                pred.last_character_index,
                                ref.last_character_index
                            )
                            -
                            max(
                                pred.first_character_index,
                                ref.first_character_index
                            ),
                        )
                        ref_len = (
                            ref.last_character_index
                            - ref.first_character_index
                        )
                        pred_len = (
                            pred.last_character_index
                            - pred.first_character_index
                        )
                        union = ref_len + pred_len - overlap
                        if union > 0 and overlap / union >= 0.05:
                            hit_count += 1
                            break
                recalls[c].append(hit_count / len(gt.sources))

        n = len(recalls[cutoffs[0]])
        print("\n🎯 Evaluation Results")
        print("=" * 40)
        print(f"📊 Questions evaluated: {n}")
        results_dict = {}
        for c in cutoffs:
            avg = sum(recalls[c]) / n if n else 0.0
            print(f"📈 Recall@{c}: {avg:.3f} ({avg * 100:.1f}%)")
            results_dict[f"recall@{c}"] = avg
        print(results_dict)
