import getpass
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data.txt"
DB_PATH = BASE_DIR / "chroma_db"
RECORD_DB_PATH = BASE_DIR / "record_manager.sqlite"

COLLECTION_NAME = "college"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_MODEL = "openrouter/free"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def get_api_key() -> str:
    if "OPENROUTER_API_KEY" not in os.environ:
        os.environ["OPENROUTER_API_KEY"] = getpass.getpass("Enter your OpenRouter API key: ")
    return os.environ["OPENROUTER_API_KEY"]