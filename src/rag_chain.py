from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from src.logger import logger
from src.guardrails import validate_question


VECTORSTORE_DIR = "vectorstore"
COLLECTION_NAME = "pdf_documents"


def load_vector_store():
    """
    Load the existing ChromaDB vector store from disk.
    """

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vector_store = Chroma(
        persist_directory=VECTORSTORE_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    return vector_store


def ask_pdf_question(question, k=4):
    """
    Retrieve relevant chunks, validate the question,
    then ask the LLM to answer using only the retrieved context.
    """

    logger.info(f"User question: {question}")

    vector_store = load_vector_store()

    retrieved_results = vector_store.similarity_search_with_relevance_scores(
        query=question,
        k=k
    )

    retrieved_docs = []

    for doc, score in retrieved_results:
        doc.metadata["relevance_score"] = score
        retrieved_docs.append(doc)

    logger.info(f"Retrieved {len(retrieved_docs)} chunks.")

    is_valid, safe_message = validate_question(question, retrieved_docs)

    if not is_valid:
        logger.warning(f"Question blocked by guardrail: {question}")
        return safe_message, retrieved_docs

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    prompt = f"""
You are a strict PDF question-answering assistant.

You must follow these rules:
1. Answer ONLY using the provided context.
2. Do NOT use outside knowledge.
3. Do NOT guess.
4. Do NOT invent names, dates, numbers, or explanations.
5. If the answer is not clearly found in the context, say exactly:
"I could not find the answer in the uploaded PDF."

Context:
{context}

User question:
{question}

Final answer:
"""

    response = llm.invoke(prompt)

    return response.content, retrieved_docs