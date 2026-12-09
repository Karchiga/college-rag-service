import asyncio
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph

from langchain_course.client import get_embeddings, get_llm
from langchain_course.config import MAX_HISTORY_TOKENS, get_api_key, CHAT_MODEL, OPENROUTER_BASE_URL
from langchain_course.profiles import PROFILES, Profile
from langchain_course.prompts import make_answer_prompt, make_rewrite_prompt
from langchain_course.store import get_vector_store

logger = logging.getLogger(__name__)


class ChatState(MessagesState):
    query: str
    context: str


def extract_query(text: str) -> str:
    match = re.search(r"\*\*(.+?)\*\*", text, flags=re.DOTALL)
    return (match.group(1) if match else text).strip(" \n\"'")


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_trimmer():
    trimmer = trim_messages(
        max_tokens=MAX_HISTORY_TOKENS,
        strategy="last",
        # Запросов к модели нет: ChatOpenAI нужен только для подсчёта токенов (tiktoken).
        # У имён вроде openrouter/free нет своей схемы подсчёта, поэтому токенизатор задан явно.
        token_counter=ChatOpenAI(
            model=CHAT_MODEL,
            base_url=OPENROUTER_BASE_URL,
            api_key=get_api_key(),
            tiktoken_model_name="gpt-4o",
        ),
        include_system=True,
        allow_partial=False,
        start_on="human",
    )
    trimmer.invoke([HumanMessage(content="прогрев")])
    return trimmer


def build_graph(profile: Profile, llm, embeddings, trimmer):
    retriever = get_vector_store(embeddings, profile.collection).as_retriever(
        search_kwargs={"k": 4}
    )
    rewriter = make_rewrite_prompt(profile) | llm | StrOutputParser() | extract_query
    answerer = make_answer_prompt(profile) | llm | StrOutputParser()

    async def rewrite(state: ChatState):
        *history, question = state["messages"]
        query = await rewriter.ainvoke(
            {"question": question.content, "history": trimmer.invoke(history)}
        )
        query = query or question.content
        logger.debug("Поисковый запрос: %s", query)
        return {"query": query}

    async def retrieve(state: ChatState):
        docs = await retriever.ainvoke(state["query"])
        return {"context": format_docs(docs)}

    async def generate(state: ChatState):
        *history, question = state["messages"]
        answer = await answerer.ainvoke({
            "context": state["context"],
            "question": question.content,
            "history": trimmer.invoke(history),
        })
        return {"messages": [AIMessage(content=answer)]}

    builder = StateGraph(ChatState)
    builder.add_node("rewrite", rewrite)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()   # история приходит во входных данных и хранится в Redis


def build_graphs() -> dict:
    """По одному графу на каждый профиль; модели и токенизатор общие."""
    llm = get_llm()
    embeddings = get_embeddings()
    trimmer = build_trimmer()
    return {
        key: build_graph(profile, llm, embeddings, trimmer)
        for key, profile in PROFILES.items()
    }


async def _cli() -> None:
    graph = build_graphs()["kit"]
    history: list = []   # в консольном режиме история хранится в списке, без Redis
    while True:
        question = input("Вопрос (пустая строка для выхода): ").strip()
        if not question:
            break
        result = await graph.ainvoke({"messages": [*history, HumanMessage(content=question)]})
        answer = result["messages"][-1].content
        history += [HumanMessage(content=question), AIMessage(content=answer)]
        print(f"[поисковый запрос] {result['query']}")
        print(answer, "\n")


def main() -> None:
    asyncio.run(_cli())


if __name__ == "__main__":
    main()