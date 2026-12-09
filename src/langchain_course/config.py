import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data.txt"
DB_PATH = BASE_DIR / "chroma_db"
RECORD_DB_PATH = BASE_DIR / "record_manager.sqlite"

COLLECTION_NAME = "college"

MAX_HISTORY_TOKENS = 1000

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_MODEL = "openrouter/free"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"

# Память диалога: Redis, сеанс живёт, пока пользователь активен, и удаляется через TTL бездействия
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
SESSION_TTL_SECONDS = int(os.environ.get("SESSION_TTL_SECONDS", "1800"))   # 30 минут бездействия
SESSION_MAX_MESSAGES = int(os.environ.get("SESSION_MAX_MESSAGES", "16"))   # хранятся последние 16 сообщений

ADMISSIONS_CONTACTS = (
    "Приёмная комиссия колледжа: телефон +7 (928) 288-98-98, "
    "электронная почта gbpou_kol_innov@e-dag.ru, "
    "адрес: г. Хасавюрт, ул. Тотурбиева, д. 61 "
    "(колледж работает с понедельника по пятницу с 08:00 до 17:00, обед с 12:00 до 13:00)."
)


def get_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Не задана переменная окружения OPENROUTER_API_KEY")
    if not key.isascii():
        raise RuntimeError(
            "API-ключ содержит не ASCII-символы (например, русскую букву). "
            "Скопируйте ключ заново и вставьте при английской раскладке."
        )
    return key