"""
RAG (Retrieval Augmented Generation) Q&A System
Using Endee as the Vector Database

Author: Your Name
Project: endee.io Internship Assignment
"""

import os
import json
from endee import Endee, Precision
from sentence_transformers import SentenceTransformer
import google.generativeai as genai  # or use openai / any LLM

# ─────────────────────────────────────────────
# STEP 1: Configuration
# ─────────────────────────────────────────────

# Set your Gemini API key (free at https://aistudio.google.com/)
# You can also swap this for OpenAI by changing the generate_answer() function
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "your-gemini-api-key-here")

# Endee vector database settings
INDEX_NAME   = "rag_documents"
DIMENSION    = 384        # matches 'all-MiniLM-L6-v2' model output size
TOP_K        = 3          # how many relevant chunks to retrieve

# ─────────────────────────────────────────────
# STEP 2: Connect to Endee & Load Embedding Model
# ─────────────────────────────────────────────

print("🔗 Connecting to Endee vector database...")
client = Endee()  # connects to http://localhost:8080 by default

print("📦 Loading embedding model (runs locally, no API needed)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("✅ Ready!\n")


# ─────────────────────────────────────────────
# STEP 3: Index Creation
# ─────────────────────────────────────────────

def create_index():
    """Create the Endee index if it doesn't exist."""
    try:
        client.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            space_type="cosine",      # cosine similarity is best for text
            precision=Precision.INT8  # INT8 saves memory without losing quality
        )
        print(f"✅ Index '{INDEX_NAME}' created in Endee.\n")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"ℹ️  Index '{INDEX_NAME}' already exists. Skipping creation.\n")
        else:
            raise e


# ─────────────────────────────────────────────
# STEP 4: Load & Chunk Documents
# ─────────────────────────────────────────────

def chunk_text(text, chunk_size=300, overlap=50):
    """
    Split a long text into smaller overlapping chunks.
    Overlap helps so important info is not split across chunks.
    """
    words = text.split()
    chunks = []
    start  = 0

    while start < len(words):
        end   = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap  # slide forward with overlap

    return chunks


def load_documents(folder_path="sample_docs"):
    """Load all .txt files from the sample_docs folder."""
    documents = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            filepath = os.path.join(folder_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            documents.append({
                "filename": filename,
                "content":  content
            })
            print(f"  📄 Loaded: {filename}")

    return documents


# ─────────────────────────────────────────────
# STEP 5: Embed & Store in Endee
# ─────────────────────────────────────────────

def ingest_documents(folder_path="sample_docs"):
    """Read documents, create embeddings, and store in Endee."""
    print("📂 Loading documents from folder...")
    documents = load_documents(folder_path)

    index = client.get_index(name=INDEX_NAME)

    vectors_to_upload = []
    doc_id = 0

    print("\n🔢 Creating embeddings and uploading to Endee...")

    for doc in documents:
        chunks = chunk_text(doc["content"])

        for i, chunk in enumerate(chunks):
            # Convert text chunk to a vector (list of numbers)
            embedding = embedder.encode(chunk).tolist()

            vectors_to_upload.append({
                "id":     f"doc_{doc_id}",
                "vector": embedding,
                "meta": {
                    "text":     chunk,         # original text stored as metadata
                    "filename": doc["filename"],
                    "chunk":    i
                }
            })
            doc_id += 1

    # Upload all vectors to Endee in one batch
    index.upsert(vectors_to_upload)
    print(f"✅ Uploaded {len(vectors_to_upload)} chunks to Endee.\n")


# ─────────────────────────────────────────────
# STEP 6: Retrieve Relevant Chunks from Endee
# ─────────────────────────────────────────────

def retrieve(question):
    """
    Convert the question to a vector and find the most similar
    chunks in Endee using vector similarity search.
    """
    query_vector = embedder.encode(question).tolist()
    index        = client.get_index(name=INDEX_NAME)

    results = index.query(vector=query_vector, top_k=TOP_K)

    # Extract the text from each result's metadata
    retrieved_chunks = []
    for result in results:
        meta = result.get("meta", {})
        if "text" in meta:
            retrieved_chunks.append({
                "text":     meta["text"],
                "filename": meta.get("filename", "unknown"),
                "score":    result.get("similarity", 0)
            })

    return retrieved_chunks


# ─────────────────────────────────────────────
# STEP 7: Generate Answer Using an LLM
# ─────────────────────────────────────────────

def generate_answer(question, context_chunks):
    """
    Send the question + retrieved context to Gemini (or any LLM)
    and get a grounded answer.
    """
    # Build the context string from retrieved chunks
    context = "\n\n---\n\n".join([c["text"] for c in context_chunks])

    prompt = f"""You are a helpful assistant. Answer the question ONLY based on the context below.
If the answer is not found in the context, say "I don't have enough information to answer that."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    # ── Using Google Gemini (free tier available) ──
    genai.configure(api_key=GEMINI_API_KEY)
    model    = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text

    # ── Swap to OpenAI if you prefer ──
    # from openai import OpenAI
    # oai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    # resp = oai.chat.completions.create(
    #     model="gpt-3.5-turbo",
    #     messages=[{"role": "user", "content": prompt}]
    # )
    # return resp.choices[0].message.content


# ─────────────────────────────────────────────
# STEP 8: Full RAG Pipeline
# ─────────────────────────────────────────────

def ask(question):
    """
    Full RAG flow:
    1. Embed the question
    2. Search Endee for relevant chunks
    3. Build a prompt with context
    4. Ask the LLM and return the answer
    """
    print(f"\n❓ Question: {question}")
    print("🔍 Searching Endee for relevant context...")

    chunks = retrieve(question)

    print(f"📎 Found {len(chunks)} relevant chunks:")
    for c in chunks:
        print(f"   [{c['filename']}] Score: {c['score']:.3f} | {c['text'][:80]}...")

    print("\n🤖 Generating answer with LLM...")
    answer = generate_answer(question, chunks)

    print(f"\n💡 Answer:\n{answer}")
    print("─" * 60)
    return answer


# ─────────────────────────────────────────────
# MAIN: Run Everything
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Create the Endee index
    create_index()

    # 2. Ingest documents (only run once; comment out after first run)
    ingest_documents("sample_docs")

    # 3. Ask questions!
    print("\n" + "═" * 60)
    print("          RAG Q&A SYSTEM — Powered by Endee")
    print("═" * 60)

    # Interactive Q&A loop
    print("\nType your question below (or 'quit' to exit):\n")
    while True:
        user_question = input("You: ").strip()
        if user_question.lower() in ["quit", "exit", "q"]:
            print("Goodbye! 👋")
            break
        if user_question:
            ask(user_question)
