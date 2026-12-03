from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_course.config import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    OPENROUTER_BASE_URL,
    get_api_key,
)


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=CHAT_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=get_api_key(),
        temperature=0,
        timeout=60,
        max_retries=2,
    )


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OPENROUTER_BASE_URL,
        api_key=get_api_key(),
        check_embedding_ctx_length=False,
        chunk_size=16,
    )