import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from openai import OpenAI
from dotenv import load_dotenv

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")
if not API_KEY:
    raise ValueError("Please set OPENROUTER_API_KEY in your .env file or environment variables.")

# -----------------------------
# OpenRouter client
# -----------------------------
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

# -----------------------------
# Config
# -----------------------------
DATA_DIR = "./data"
INDEX_FILE = "index.faiss"
STORE_FILE = "store.pkl"
EMBED_MODEL = "all-MiniLM-L6-v2"

embedder = SentenceTransformer(EMBED_MODEL)

# -----------------------------
# Index building
# -----------------------------
def build_index():
    texts = []
    for file in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, file)
        if file.endswith(".pdf"):
            reader = PdfReader(path)
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    texts.append(text)
        elif file.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())

    # Split into chunks
    chunks = []
    for text in texts:
        for i in range(0, len(text), 500):
            chunks.append(text[i:i+500])

    embeddings = embedder.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # Save to disk
    with open(STORE_FILE, "wb") as f:
        pickle.dump(chunks, f)
    faiss.write_index(index, INDEX_FILE)
    print("✅ Index built successfully.")

# -----------------------------
# Retrieval
# -----------------------------
def retrieve(query, k=3):
    if not os.path.exists(INDEX_FILE) or not os.path.exists(STORE_FILE):
        build_index()

    index = faiss.read_index(INDEX_FILE)
    with open(STORE_FILE, "rb") as f:
        chunks = pickle.load(f)

    q_emb = embedder.encode([query])
    D, I = index.search(q_emb, k)
    results = [chunks[i] for i in I[0] if i < len(chunks)]
    return results

# -----------------------------
# Build prompt
# -----------------------------
def build_prompt(context_chunks, question):
    ctx_text = "\n".join(context_chunks)
    prompt = f"""
You are a disaster management assistant.
Use the following context to answer the user query:

Context:
{ctx_text}

Question:
{question}

Answer in a clear and helpful way:
"""
    return prompt

# -----------------------------
# Chat function
# -----------------------------
def chat(user_question):
    docs = retrieve(user_question)
    prompt = build_prompt(docs, user_question)

    # Using the new DeepSeek Chat model syntax
    response = client.chat.completions.create(
        model="deepseek-chat-v3.1:free",
        messages=[
            {"role": "system", "content": "You are a helpful disaster management assistant."},
            {"role": "user", "content": prompt}
        ],
        extra_headers={  # optional
            "HTTP-Referer": "https://your-site.com",
            "X-Title": "Disaster Chatbot"
        },
        extra_body={}  # optional
    )

    answer = response.choices[0].message.content
    return {"question": user_question, "answer": answer, "sources": docs}

# -----------------------------
# CLI Entry
# -----------------------------
if __name__ == "__main__":
    import sys
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg.lower() == "build index":
        build_index()
    else:
        q = arg if arg else "What should we do during an earthquake?"
        result = chat(q)
        print("🤖 Bot:", result["answer"])
        print("📖 Sources:", result["sources"])
