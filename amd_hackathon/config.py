# config.py
from pathlib import Path

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

# Load GROQ_API_KEY from .env (project root or amd_hackathon/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_APP_DIR = Path(__file__).resolve().parent
for _env_file in (_PROJECT_ROOT / ".env", _APP_DIR / ".env"):
    if _env_file.exists() and _env_file.stat().st_size > 0:
        load_dotenv(_env_file, override=True)

STORE_DIR = "store"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3"
GROQ_LLAMA_MODEL="llama-3.1-8b-instant"
GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
WHISPER_MODEL = "base"
MAX_VOICE_SECONDS = 30
IMAGE_OUTPUT_DIR = "store/images"
TABLES_DIR = "images"
TABLES_STORE_JSON = "tables_store.json"
PDF_FILE_PATH = "/Users/bbhavna/Desktop/rag_hackathon/testing_2.pdf"
UPLOAD_DIR = "uploads"

PARENT_MAX_CHARS = 1500
CHILD_MAX_CHARS = 400

# Centralized embedding engine instance
embedding_model = OllamaEmbeddings(model="nomic-embed-text")

# Auto-create folders
Path(STORE_DIR).mkdir(parents=True, exist_ok=True)
Path(IMAGE_OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
Path(TABLES_DIR).mkdir(parents=True, exist_ok=True)
Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)