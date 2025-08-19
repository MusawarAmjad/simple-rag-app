import os, textwrap, requests
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import streamlit as st

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"
TOP_K = 4

load_dotenv()
PROVIDER = os.environ.get("RAG_LLM_PROVIDER", "groq")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama3-70b-8192")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

@st.cache_resource
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR, settings=Settings(allow_reset=False))
    return client.get_collection(COLLECTION_NAME)

def call_llm(prompt):
    if PROVIDER.lower() == "groq":
        if not GROQ_API_KEY: raise RuntimeError("GROQ_API_KEY not set")
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": "Answer strictly from the provided context and cite sources by filename."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 700
        }
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    elif PROVIDER.lower() == "openai":
        if not OPENAI_API_KEY: raise RuntimeError("OPENAI_API_KEY not set")
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": "Answer strictly from the provided context and cite sources by filename."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 700
        }
        r = requests.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    else:
        raise RuntimeError("Unsupported provider")

def main():
    global PROVIDER   # ✅ declare first

    st.set_page_config(page_title="Simple RAG", page_icon="🔎", layout="wide")
    st.title("🔎 Simple RAG (Chroma + MiniLM + Groq/OpenAI)")

    st.sidebar.header("Settings")
    provider = st.sidebar.selectbox("LLM Provider", ["groq", "openai"], index=0 if PROVIDER=="groq" else 1)
    st.sidebar.write("Top-K retrieval")
    topk = st.sidebar.slider("k", min_value=1, max_value=10, value=TOP_K, step=1)

    query = st.text_input("Ask a question about your documents")
    if st.button("Search & Answer") and query.strip():
        embedder = get_embedder()
        col = get_collection()

        q_emb = embedder.encode([query], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=q_emb, n_results=topk, include=["documents","metadatas","distances"])
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        dists = res["distances"][0] if res["distances"] else []

        st.subheader("Retrieved Chunks")
        for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
            st.markdown(f"**Result {i}** — source: `{meta.get('source','unknown')}`, score: `{1-dist:.3f}`")
            st.code(textwrap.shorten(doc, width=800, placeholder=" ..."))

        if docs:
            context_blocks = []
            for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
                fname = meta.get("source", "unknown")
                context_blocks.append(f"[Chunk {i} | {fname} | score={1-dist:.3f}]\n{doc}\n")
            prompt = f"""Use the CONTEXT to answer the QUESTION. If not enough info, say so. Cite sources (filename).
QUESTION: {query}

CONTEXT:
{chr(10).join(context_blocks)}"""

            # temporarily override provider via UI
            PROVIDER = provider   # ✅ safe now

            with st.spinner("Calling LLM..."):
                try:
                    answer = call_llm(prompt)
                    st.subheader("Answer")
                    st.write(answer)
                except Exception as e:
                    st.error(str(e))
        else:
            st.warning("No results returned. Did you build the DB and add files in /data?")

    st.info("Tip: If you add/modify files, rebuild the DB via CLI: `python rag_pipeline.py --build`")

if __name__ == "__main__":
    main()
