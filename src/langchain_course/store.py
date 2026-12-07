from langchain_chroma import Chroma
from langchain_classic.indexes import SQLRecordManager, index
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from langchain_course.config import COLLECTION_NAME, DB_PATH, RECORD_DB_PATH


def get_vector_store(embeddings: OpenAIEmbeddings, collection_name: str = COLLECTION_NAME) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH),
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_record_manager() -> SQLRecordManager:
    record_manager = SQLRecordManager(
        namespace=f"chroma/{COLLECTION_NAME}",
        db_url=f"sqlite:///{RECORD_DB_PATH}",
    )
    record_manager.create_schema()   
    return record_manager


def sync_index(chunks: list[Document], embeddings: OpenAIEmbeddings) -> dict:
    """Синхронизирует Chroma с файлом: добавляет, обновляет, удаляет, пропускает."""
    return index(
        chunks,
        get_record_manager(),
        get_vector_store(embeddings),
        cleanup="incremental",
        source_id_key="source",
        key_encoder="sha256",
    )