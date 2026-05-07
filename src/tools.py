from src.rag_chain import load_vector_store
from src.logger import logger


def pdf_search(query: str):
    vector_store = load_vector_store()

    docs = vector_store.similarity_search(query, k=4)

    logger.info("Tool used: PDF Search")

    if not docs:
        return "No relevant information found in the PDF."

    return "\n\n".join(doc.page_content for doc in docs)


def pdf_summary(query: str):
    vector_store = load_vector_store()

    docs = vector_store.similarity_search(query, k=4)

    logger.info("Tool used: PDF Summary")

    if not docs:
        return "No content available to summarize."

    return "\n\n".join(doc.page_content for doc in docs)