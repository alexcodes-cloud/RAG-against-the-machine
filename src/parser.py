from pathlib import Path
from src.models import Chunk


def make_chunk(file_path: Path, text: str, start: int) -> dict:
    return Chunk(
        file_path=str(file_path),
        content=text,
        first_character_index=start,
        last_character_index=start + len(text) - 1,
    ).model_dump()


def chunk_by_separators(
        file_path: Path,
        text: str,
        offset: int,
        separators: list,
        max_size: int = 2000,
        overlap: int = 200
) -> list:
    if len(text) <= max_size:
        return [make_chunk(file_path, text, offset)]

    for i, separator in enumerate(separators):
        parts = text.split(separator)
        if len(parts) == 1:
            continue

        chunks = []
        current = ""
        current_offset = offset

        for part in parts:
            candidate = (current + separator + part) if current else part
            if len(candidate) <= max_size:
                current = candidate
            else:
                if current:
                    chunks += chunk_by_separators(
                        file_path,
                        current,
                        current_offset,
                        separators[i + 1:],
                        max_size,
                        overlap
                    )
                    current_offset += len(current + separator) - overlap
                current = part

        if current:
            chunks += chunk_by_separators(
                file_path,
                current,
                current_offset,
                separators[i + 1:],
                max_size,
                overlap
            )

        return chunks

    step = max_size - overlap
    return [
        make_chunk(file_path, text[s:s + max_size], offset + s)
        for s in range(0, len(text), step)
    ]


def chunk_by_size(
        file_path: Path,
        text: str,
        offset: int,
        max_size: int = 2000,
        overlap: int = 200
) -> list:
    step = max_size - overlap
    return [
        make_chunk(file_path, text[s:s + max_size], offset + s)
        for s in range(0, len(text), step)
    ]


def chunk_python(
        file_path: Path,
        text: str,
        max_size: int = 2000,
        overlap: int = 200
) -> list:
    PYTH_SEP = [
        "\nclass ",
        "\ndef ",
        "\n\n",
        "\n",
        " "
    ]
    return chunk_by_separators(file_path, text, 0, PYTH_SEP, max_size, overlap)


def chunk_file(file_path: Path, max_size: int = 2000) -> list:
    if file_path.suffix not in (".py", ".md", ".txt"):
        return []

    text = file_path.read_text(encoding="utf-8")

    if file_path.suffix == ".py":
        return chunk_python(file_path, text, max_size, 50)

    if file_path.suffix == ".md":
        return chunk_by_size(file_path, text, 0, max_size, 250)

    if file_path.suffix == ".txt":
        return chunk_by_size(file_path, text, 0, max_size, 200)

    return []


def parse_directory(path: Path, max_size: int = 2000) -> list:
    chunks = []
    for file_path in Path(path).rglob("*"):
        if not file_path.is_file():
            continue
        chunks += chunk_file(file_path, max_size)
    return chunks
