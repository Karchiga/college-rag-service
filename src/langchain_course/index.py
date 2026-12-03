from langchain_course.client import get_embeddings
from langchain_course.config import DATA_PATH
from langchain_course.loader import load_chunks
from langchain_course.store import sync_index


def main() -> None:
    chunks = load_chunks(DATA_PATH)
    print(f"Чанков в файле: {len(chunks)}")

    result = sync_index(chunks, get_embeddings())
    print(result)


if __name__ == "__main__":
    main()