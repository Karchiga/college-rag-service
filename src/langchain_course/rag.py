from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from langchain_course.client import get_embeddings, get_llm
from langchain_course.store import get_vector_store

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Ты помощник Колледжа инновационных технологий для абитуриентов и студентов. "
        "Отвечай кратко и по-русски, опираясь только на контекст ниже. "
        "Если в контексте нет ответа, так и скажи и посоветуй обратиться в приёмную комиссию. "
        "Не придумывай данные.\n\nКонтекст:\n{context}",
    ),
    ("human", "{question}"),
])

retriever = get_vector_store(get_embeddings()).as_retriever(search_kwargs={"k": 4})


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | get_llm()
    | StrOutputParser()
)

if __name__ == "__main__":
    while True:
        question = input("Вопрос (пустая строка для выхода): ").strip()
        if not question:
            break
        print(chain.invoke(question), "\n")