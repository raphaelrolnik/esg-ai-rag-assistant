import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

load_dotenv(".env")

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "FAISS_index"
INDEX_FAISS = INDEX_DIR / "index.faiss"
INDEX_PKL = INDEX_DIR / "index.pkl"


def main() -> None:
    logger.info("Checking FAISS index files...")
    logger.info("Index directory: %s", INDEX_DIR)
    logger.info("index.faiss exists: %s", INDEX_FAISS.is_file())
    logger.info("index.pkl exists: %s", INDEX_PKL.is_file())

    if not INDEX_FAISS.is_file() or not INDEX_PKL.is_file():
        logger.warning("Index files missing. Build the index before running verification.")
        return

    try:
        embeddings = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
        vector_store = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("FAISS index loaded successfully.")
        logger.info("Number of stored documents: %d", len(vector_store.docstore._dict))

    except Exception as e:
        logger.error("Failed to load FAISS index (%s)", e)


if __name__ == "__main__":
    main()
