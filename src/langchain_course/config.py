import getpass
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data.txt"
DB_PATH = BASE_DIR / "chroma_db"
RECORD_DB_PATH = BASE_DIR / "record_manager.sqlite"

COLLECTION_NAME = "college"

MAX_HISTORY_TOKENS = 1000

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_MODEL = "openrouter/free"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"

ADMISSIONS_CONTACTS = (
    "Приёмная комиссия колледжа: телефон +7 (928) 288-98-98, "
    "электронная почта gbpou_kol_innov@e-dag.ru, "
    "адрес: г. Хасавюрт, ул. Тотурбиева, д. 61 "
    "(колледж работает с понедельника по пятницу с 08:00 до 17:00, обед с 12:00 до 13:00)."
)

def get_api_key() -> str:
    if "OPENROUTER_API_KEY" not in os.environ:
        os.environ["OPENROUTER_API_KEY"] = getpass.getpass("Enter your OpenRouter API key: ")
    return os.environ["OPENROUTER_API_KEY"]