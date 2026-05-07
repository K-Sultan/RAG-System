# 📄 PDF RAG Chat

PDF RAG Chat is an interactive AI-powered web application built with Streamlit and LangChain. It allows users to upload a PDF document, extract and index its content using OpenAI embeddings and ChromaDB, and securely ask strictly context-bound questions via an AI Agent.

## 🚀 Features

- **PDF Upload and Processing**: Provide a PDF file through the Streamlit interface and quickly extract its textual content.
- **Text Chunking**: Automatically processes extracted text into manageable chunks using LangChain's text splitters.
- **Local Vector Storage**: Utilizes ChromaDB to persist vector embeddings locally, ensuring fast retrieval.
- **Intelligent RAG (Retrieval-Augmented Generation)**: Uses OpenAI's `text-embedding-3-small` for embeddings and `gpt-4o-mini` to query contents. 
- **AI Guardrails**: Includes a built-in validation step to ensure user questions are safe, robust, and only answered based strictly on the provided context (no hallucination).
- **Agentic Workflow**: Contains agent integration to intelligently route logic, retrieve context, and generate precise answers.

## 📁 Project Structure

```
pdf-rag-chat/
├── app.py                   # Main Streamlit application
├── .env                     # Environment variables (OpenAI API key)
├── requirments.txt          # Python dependencies
├── data/
│   └── uploads/             # Stores uploaded PDFs
├── logs/                    # Application logs
├── vectorstore/             # Local Chroma DB persistence directory
└── src/                     # Core logic modules
    ├── __init__.py
    ├── agent.py             # LangChain AI agent integration
    ├── config.py            # Environment configurations setup
    ├── guardrails.py        # Validates questions against the context
    ├── logger.py            # Standardized application logging
    ├── pdf_loader.py        # PDF ingestion and parsing
    ├── rag_chain.py         # Handles vector DB loading and RAG logic
    ├── text_splitter.py     # Splits text documents into semantic chunks
    ├── tools.py             # Tools used by the Agent
    └── vector_store.py      # ChromaDB initialization and indexing
```

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd pdf-rag-chat
   ```

2. **Create a virtual environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On MacOS/Linux
   venv\Scripts\activate     # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirments.txt
   ```

4. **Set up Environment Variables:**
   Create a `.env` file in the root directory and add your OpenAI API key:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## 💻 Usage

1. **Run the application:**
   ```bash
   streamlit run app.py
   ```
2. Open your browser to the local address provided (typically `http://localhost:8501`).
3. **Upload** your PDF.
4. Preview the text and chunks, then click **Index PDF**.
5. **Ask questions** strictly about the content provided in the PDF!

## ⚙️ Technologies Used

- **UI Framework**: [Streamlit](https://streamlit.io/)
- **LLM Framework**: [LangChain](https://www.langchain.com/)
- **Embeddings and LLM**: [OpenAI](https://openai.com/) (`text-embedding-3-small` & `gpt-4o-mini`)
- **Vector Database**: [ChromaDB](https://www.trychroma.com/)
- **Document Extracting**: PyPDF

## 📝 Logging

The application maintains logs in the `logs/app.log` file, making it easy to track indexing operations, queries, and guardrail validations natively.
