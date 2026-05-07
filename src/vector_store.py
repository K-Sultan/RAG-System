import os
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from src.logger import logger


VECTORSTORE_DIR = "vectorstore"
COLLECTION_NAME = "pdf_documents"


def create_vector_store(chunks):
    """
    Create embeddings for PDF chunks and store them in ChromaDB.
    Returns the Chroma vector store object.
    """

    try:
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)

        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=VECTORSTORE_DIR,
            collection_name=COLLECTION_NAME
        )

        logger.info(
            f"Vector store created successfully with {len(chunks)} chunks."
        )

        return vector_store

    except Exception as e:
        logger.error(f"Vector store creation failed: {e}")
        return None