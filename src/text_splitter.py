from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.logger import logger


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def split_text_into_chunks(text):
    """
    Split extracted PDF text into smaller LangChain Document chunks.
    Returns a list of Document objects.
    """

    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len
        )

        chunks = text_splitter.create_documents([text])

        logger.info(f"Text split into {len(chunks)} chunks.")

        return chunks

    except Exception as e:
        logger.error(f"Text splitting failed: {e}")
        return []