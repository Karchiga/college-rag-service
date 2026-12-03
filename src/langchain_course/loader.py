import re
from pathlib import Path

from langchain_core.documents import Document

SEPARATOR = r"\r?\n=====\r?\n"


def load_chunks(path: Path) -> list[Document]:
    """Читает файл и делит его на чанки по строке =====."""
    text = path.read_text(encoding="utf-8")

    chunks = []
    for part in re.split(SEPARATOR, text):
        part = part.strip()
        if not part.startswith("РАЗДЕЛ:"):
            continue  # пропускаем шапку файла
        title = part.splitlines()[0].replace("РАЗДЕЛ:", "").strip()
        chunks.append(Document(
            page_content=part,
            metadata={"section": title, "source": path.name},
        ))
    return chunks