import streamlit as st

from src.config import OPENAI_API_KEY
from src.logger import logger
from src.pdf_loader import save_uploaded_file, extract_text_from_pdf
from src.text_splitter import split_text_into_chunks
from src.vector_store import create_vector_store
from src.rag_chain import load_vector_store
from src.guardrails import validate_question
from src.agent import run_agent


# ==============================
# Page Config
# ==============================
st.set_page_config(page_title="PDF RAG Chat", page_icon="📄")

st.title("📄 PDF RAG Chat")
st.write("Upload a PDF, index it, then ask questions about it.")

logger.info("App started successfully.")


# ==============================
# Upload PDF
# ==============================
uploaded_file = st.file_uploader(
    "Upload your PDF file",
    type=["pdf"]
)


if uploaded_file is not None:
    st.success(f"File uploaded: {uploaded_file.name}")

    # ==============================
    # Save PDF
    # ==============================
    file_path = save_uploaded_file(uploaded_file)

    # ==============================
    # Extract Text
    # ==============================
    st.info("Extracting text from PDF...")
    extracted_text = extract_text_from_pdf(file_path)

    if extracted_text:
        st.success("Text extracted successfully.")

        with st.expander("Preview extracted text"):
            st.text(extracted_text[:3000])

        # ==============================
        # Split Text
        # ==============================
        st.info("Splitting text into chunks...")
        chunks = split_text_into_chunks(extracted_text)

        if chunks:
            st.success(f"Text split into {len(chunks)} chunks.")

            with st.expander("Preview first chunk"):
                st.write(chunks[0].page_content)

            # ==============================
            # Index Button
            # ==============================
            if st.button("Index PDF"):
                st.info("Creating embeddings and storing in ChromaDB...")

                vector_store = create_vector_store(chunks)

                if vector_store:
                    st.session_state["pdf_indexed"] = True
                    st.success("PDF indexed successfully.")
                else:
                    st.error("Indexing failed. Check logs/app.log.")

            # ==============================
            # Ask Questions (Agent)
            # ==============================
            if st.session_state.get("pdf_indexed"):
                st.subheader("Ask a question about your PDF")

                question = st.text_input("Your question")

                if question:
                    with st.spinner("Processing with AI agent..."):

                        # ==============================
                        # Load Vector Store
                        # ==============================
                        vector_store = load_vector_store()

                        # ==============================
                        # Retrieve (for validation only)
                        # ==============================
                        retrieved_results = vector_store.similarity_search_with_relevance_scores(
                            query=question,
                            k=4
                        )

                        retrieved_docs = []
                        for doc, score in retrieved_results:
                            doc.metadata["relevance_score"] = score
                            retrieved_docs.append(doc)

                        logger.info(f"Retrieved {len(retrieved_docs)} chunks for validation.")

                        # ==============================
                        # Guardrails
                        # ==============================
                        is_valid, safe_message = validate_question(
                            question,
                            retrieved_docs
                        )

                        if not is_valid:
                            st.warning(safe_message)

                        else:
                            # ==============================
                            # Run Agent
                            # ==============================
                            answer = run_agent(question)

                            st.subheader("Answer")
                            st.write(answer)

                            # ==============================
                            # Show Sources
                            # ==============================
                            with st.expander("Retrieved source/context snippets"):
                                for i, doc in enumerate(retrieved_docs, start=1):
                                    score = doc.metadata.get("relevance_score", "N/A")

                                    st.markdown(f"### Source chunk {i}")
                                    st.write(f"Relevance score: {score}")
                                    st.write(doc.page_content[:1000])

        else:
            st.error("Text splitting failed.")

    else:
        st.error("Could not extract text from this PDF.")