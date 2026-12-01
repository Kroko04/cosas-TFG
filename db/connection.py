import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "RAG_DATABASE_URL",
    "postgresql://rag_user:rag_pass@postgres:5432/rag_tfg",
)


def get_connection():
    return psycopg.connect(DATABASE_URL)