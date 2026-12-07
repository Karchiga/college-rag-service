import re
import uuid
from operator import itemgetter

from langchain_core.messages import AIMessage, HumanMessage, trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from langchain_course.client import get_embeddings, get_llm
from langchain_course.config import MAX_HISTORY_TOKENS, get_api_key
from langchain_course.prompts import answer_prompt
from langchain_course.store import get_vector_store

llm = get_llm()
retriever = get_vector_store(get_embeddings()).as_retriever(search_kwargs={"k": 4})

rewrite_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Ты помогаешь искать информацию в базе знаний Колледжа инновационных технологий "
        "(специальности, поступление, документы, стипендии, обучение, контакты). "
        "По истории диалога и последнему вопросу сформулируй короткий самодостаточный "
        "поисковый запрос. Если вопрос уточняющий («а сколько он длится?», «а на другую "
        "специальность?»), подставь вместо местоимений и отсылок предмет, о котором шла речь. "
        "Убери всё, что не относится к вопросу, сохрани ключевые слова. "
        "Верни только запрос, заключённый в символы '**'.",
    ),
    MessagesPlaceholder("history"),
    ("human", "Вопрос: {question}\nЗапрос:"),
])


def extract_query(text: str) -> str:
    """Достаёт запрос из **...**; если модель не поставила маркеры, берёт весь текст."""
    match = re.search(r"\*\*(.+?)\*\*", text, flags=re.DOTALL)
    return (match.group(1) if match else text).strip(" \n\"'")


def print_query(query: str) -> str:
    """Выводит запрос для отладки и возвращает его дальше без изменений."""
    print(f"[поисковый запрос] {query}")
    return query


rewriter = rewrite_prompt | llm | StrOutputParser() | extract_query | print_query


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


chain = (
    {
        "context": rewriter | retriever | format_docs,
        "question": itemgetter("question"),
        "history": itemgetter("history"),
    }
    | answer_prompt
    | llm
    | StrOutputParser()
)


trimmer = trim_messages(
    max_tokens=MAX_HISTORY_TOKENS,
    strategy="last",
    token_counter=ChatOpenAI(model="gpt-4o", api_key=get_api_key()),
    include_system=True,
    allow_partial=False,
    start_on="human",
)


def call_rag(state: MessagesState):
    *history, question = state["messages"]       
    answer = chain.invoke({
        "question": question.content,
        "history": trimmer.invoke(history),     
    })
    return {"messages": [AIMessage(content=answer)]}


builder = StateGraph(MessagesState)
builder.add_node("rag", call_rag)
builder.add_edge(START, "rag")
builder.add_edge("rag", END)
graph = builder.compile(checkpointer=MemorySaver())


def main() -> None:
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    while True:
        question = input("Вопрос (пустая строка для выхода): ").strip()
        if not question:
            break
        result = graph.invoke({"messages": [HumanMessage(content=question)]}, config)
        print(result["messages"][-1].content, "\n")


if __name__ == "__main__":
    main()