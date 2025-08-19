# Simple RAG Application

A Retrieval-Augmented Generation application built with ChromaDB, Sentence Transformers, and OpenAI/Groq.

## Setup

1.  Clone this repository
2.  Create a virtual environment: `python -m venv venv`
3.  Activate the virtual environment:
    -   Windows: `venv\Scripts\activate`
    -   Mac/Linux: `source venv/bin/activate`
4.  Install dependencies
5.  **Copy the example environment file:**
    ```bash
    cp .env.example .env
    ```
6.  **Edit `.env`** and add your actual API keys
7.  Add your documents to the `data/` folder
8.  Build the vector database: `python rag_pipeline.py --build`
9.  Run the web app: `streamlit run streamlit_app.py`