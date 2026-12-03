import sys

from langchain_course.client import get_embeddings
from langchain_course.store import get_vector_store


def main() -> None:
    question = " ".join(sys.argv[1:]) or "Питание бесплатное?"

    store = get_vector_store(get_embeddings())
    for doc in store.similarity_search(question, k=2):
        print(f"[{doc.metadata.get('section')}]")
        print(doc.page_content)
        print("---")


if __name__ == "__main__":
    main()