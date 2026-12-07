from dataclasses import dataclass

from langchain_course.config import ADMISSIONS_CONTACTS, COLLECTION_NAME


@dataclass(frozen=True)
class Profile:
    """Описание одного ассистента: кому отвечает, как себя ведёт, откуда берёт знания."""

    key: str                       # X-Site-Key
    collection: str                # коллекция Chroma с базой знаний
    name: str                      # имя ассистента в интерфейсе
    greeting: str                  # приветствие в начале диалога
    suggestions: tuple[str, ...]   # подсказки с типовыми вопросами
    persona: str                   # кто такой ассистент (начало системного промпта)
    scope: str                     # темы ассистента (для вежливого отказа по посторонним вопросам)
    kb_description: str            # описание базы знаний для шага переписывания запроса
    contacts: str                  # контакты, которые бот даёт, когда не знает ответа
    allowed_origins: tuple[str, ...] = ()   


KIT = Profile(
    key="kit",
    collection=COLLECTION_NAME,
    name="КитGPT",
    greeting=(
        "Здравствуйте! Я КитGPT, помощник Колледжа инновационных технологий. "
        "Спросите о поступлении, специальностях, документах или стипендиях."
    ),
    suggestions=(
        "Какие специальности есть в колледже?",
        "Какие документы нужны для поступления?",
        "Есть ли общежитие?",
    ),
    persona=(
        "Ты КитGPT, виртуальный помощник Колледжа инновационных технологий (г. Хасавюрт). "
        "Ты помогаешь абитуриентам, студентам и их родителям: отвечаешь на вопросы о колледже."
    ),
    scope=(
        "помогаешь только по вопросам колледжа "
        "(поступление, специальности, учёба, документы, стипендии, контакты)"
    ),
    kb_description=(
        "базе знаний Колледжа инновационных технологий "
        "(специальности, поступление, документы, стипендии, обучение, контакты)"
    ),
    contacts=ADMISSIONS_CONTACTS,
    allowed_origins=("https://khaskit.ru", "https://www.khaskit.ru"),
)

PROFILES = {profile.key: profile for profile in (KIT,)}