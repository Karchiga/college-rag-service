import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from langchain_course.client import get_embeddings, get_llm
from langchain_course.prompts import answer_prompt
from langchain_course.store import get_vector_store

llm = get_llm()
retriever = get_vector_store(get_embeddings()).as_retriever(search_kwargs={"k": 4})

rewrite_prompt = ChatPromptTemplate.from_template(
    "Ты помогаешь искать информацию в базе знаний Колледжа инновационных технологий "
    "(специальности, поступление, документы, стипендии, обучение, контакты). "
    "Сформулируй короткий поисковый запрос, который лучше всего подходит, чтобы найти ответ "
    "на вопрос ниже. Убери всё, что не относится к вопросу, сохрани ключевые слова. "
    "Верни только запрос, заключённый в символы '**'.\n\n"
    "Вопрос: {question}\nЗапрос:"
)


def extract_query(text: str) -> str:
    match = re.search(r"\*\*(.+?)\*\*", text, flags=re.DOTALL)
    return (match.group(1) if match else text).strip(" \n\"'")


def print_query(query: str) -> str:
    print(f"[поисковый запрос] {query}")
    return query


rewriter = rewrite_prompt | llm | StrOutputParser() | extract_query | print_query


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


chain = (
    {"context": rewriter | retriever | format_docs, "question": RunnablePassthrough()}
    | answer_prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    while True:
        question = input("Вопрос (пустая строка для выхода): ").strip()
        if not question:
            break
        print(chain.invoke(question), "\n")