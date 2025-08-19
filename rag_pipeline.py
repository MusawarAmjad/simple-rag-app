import os, glob, uuid, textwrap, requests, time
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from pypdf import PdfReader
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ----------------------------
# Config
# ----------------------------
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "my_docs"
DATA_DIR = "data"
TOP_K = 4
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

load_dotenv()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# ----------------------------
# Helpers: load files
# ----------------------------
def load_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def load_pdf(path):
    """Simple PDF loader using pypdf only"""
    try:
        reader = PdfReader(path)
        parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text and text.strip():
                parts.append(text)
        return "\n".join(parts) if parts else ""
    except Exception as e:
        print(f"   Error reading PDF {path}: {e}")
        return ""

def read_corpus(data_dir):
    docs = []
    for path in glob.glob(os.path.join(data_dir, "**/*"), recursive=True):
        if os.path.isdir(path): 
            continue
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".txt":
                text = load_txt(path)
            elif ext == ".pdf":
                text = load_pdf(path)
            else:
                continue
            if text and text.strip():
                docs.append((path, text))
                print(f"✓ Loaded {os.path.basename(path)}: {len(text)} characters")
            else:
                print(f"✗ Empty content: {os.path.basename(path)}")
        except Exception as e:
            print(f"Skipping {path}: {e}")
    return docs

# ----------------------------
# Chunking
# ----------------------------
def chunk_text(text, max_tokens=350, overlap=60):
    max_chars = max_tokens * 4
    step = max_chars - overlap * 4
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+max_chars]
        chunks.append(chunk)
        i += step
    return [c.strip() for c in chunks if c.strip()]

# ----------------------------
# Build / connect Chroma
# ----------------------------
def get_chroma():
    client = chromadb.PersistentClient(path=PERSIST_DIR, settings=Settings(allow_reset=False))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except:
        collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    return client, collection

# ----------------------------
# Debug file reading
# ----------------------------
def debug_file_loading():
    """Prints detailed info about all files in the data directory."""
    print("\n🔍 DEBUG: Scanning data directory...")
    data_path = Path(DATA_DIR)
    
    if not data_path.exists():
        print(f"❌ ERROR: The directory '{DATA_DIR}' does not exist!")
        return
        
    all_files = list(data_path.glob('*'))
    print(f"Found {len(all_files)} files in '{DATA_DIR}':")
    for file_path in all_files:
        print(f"  - {file_path.name} (Size: {file_path.stat().st_size} bytes)")
    
    print("\n📖 File extensions found:")
    for file_path in all_files:
        ext = file_path.suffix.lower()
        print(f"  - {file_path.name} -> extension: '{ext}'")

# ----------------------------
# Populate DB
# ----------------------------
def build_db():
    print("🔧 Loading embedding model...")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    # First, debug what files we find
    debug_file_loading()
    
    print(f"\n📚 Reading files from: {DATA_DIR}")
    corpus = read_corpus(DATA_DIR)
    
    if not corpus:
        print("❌ No files could be loaded. Check file formats and content.")
        return

    print(f"📦 Successfully loaded {len(corpus)} files")
    
    client, collection = get_chroma()

    print("🧱 Chunking + embedding + upserting into Chroma...")
    all_ids = []
    all_texts = []
    all_metadatas = []
    all_embeddings = []

    for path, full_text in corpus:
        chunks = chunk_text(full_text)
        print(f"   {os.path.basename(path)} -> {len(chunks)} chunks")
        
        for chunk in chunks:
            embedding = embedder.encode([chunk], normalize_embeddings=True).tolist()[0]
            all_ids.append(str(uuid.uuid4()))
            all_texts.append(chunk)
            all_metadatas.append({"source": os.path.basename(path)})
            all_embeddings.append(embedding)

    if not all_texts:
        print("❌ No chunks created. Check if files have sufficient text content.")
        return

    collection.upsert(
        ids=all_ids,
        documents=all_texts,
        metadatas=all_metadatas,
        embeddings=all_embeddings
    )
    print(f"✅ Inserted {len(all_texts)} chunks into Chroma at '{PERSIST_DIR}'")

# ----------------------------
# Retrieval with threshold
# ----------------------------
def retrieve(query, top_k=TOP_K, threshold=0.3):
    """
    Retrieve top_k documents from Chroma based on semantic similarity.
    
    Args:
        query (str): User query
        top_k (int): Number of top results to fetch
        threshold (float): Minimum cosine similarity required

    Returns:
        list of tuples: (document, metadata, similarity)
    """
    # Load embedder and Chroma client
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    client, collection = get_chroma()

    # Encode query
    q_emb = embedder.encode([query], normalize_embeddings=True).tolist()

    # Query Chroma
    res = collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    # Filter by similarity threshold
    seen = set()
    filtered = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = 1 - dist  # cosine similarity
        key = (doc, meta.get("source", ""))  # unique key
        if sim >= threshold and key not in seen:
            seen.add(key)
            filtered.append((doc, meta, sim))

    # Sort results by similarity (highest first)
    filtered.sort(key=lambda x: x[2], reverse=True)

    return filtered


# ----------------------------
# LLM calls
# ----------------------------
def call_llm_generic(url, api_key, model, prompt, retries=3):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer using the provided context and cite sources."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 500
    }
    
    for attempt in range(retries):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=30)
            if response.status_code == 429:
                wait_time = 5 * (attempt + 1)
                print(f"⏳ Rate limited. Waiting {wait_time} seconds...")
                time.sleep(wait_time)
                continue
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt == retries - 1:
                raise e
            wait_time = 3 * (attempt + 1)
            print(f"⚠️ Error: {e}. Retrying in {wait_time} seconds...")
            time.sleep(wait_time)
    
    raise Exception("❌ Failed after multiple retries")

def call_openai(prompt):
    return call_llm_generic(
        "https://api.openai.com/v1/chat/completions",
        OPENAI_API_KEY,
        OPENAI_MODEL,
        prompt
    )

def ask_llm(question, retrieved):
    if not retrieved:
        return "❌ No relevant information found in the database."
    
    context_blocks = []
    for i, (doc, meta, sim) in enumerate(retrieved, 1):
        fname = meta.get("source", "unknown")
        context_blocks.append(f"[From {fname}]\n{doc}\n")
    
    context = "\n".join(context_blocks)
    prompt = f"""Based on this context, answer the question clearly and concisely.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
    
    try:
        return call_openai(prompt)
    except Exception as e:
        return f"❌ Error generating answer: {str(e)}"

# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build the Chroma DB")
    parser.add_argument("--ask", type=str, help="Ask a question")
    args = parser.parse_args()

    if args.build:
        build_db()
    if args.ask:
        hits = retrieve(args.ask)
        print("\n🔎 Retrieved information:")
        for i, (doc, meta, sim) in enumerate(hits, 1):
            print(f"\n--- Source: {meta.get('source')} (similarity: {sim:.3f}) ---")
            print(textwrap.shorten(doc, width=300, placeholder='...'))
        
        print("\n🧠 Generating answer...")
        answer = ask_llm(args.ask, hits)
        print(f"\n💡 Answer:\n{answer}")
