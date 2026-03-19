# 📚 RAG Q&A System — Powered by Endee Vector Database

> **Internship Project** for [endee.io](https://endee.io) — Built using Endee as the vector database for a Retrieval Augmented Generation (RAG) pipeline.

---

## 🧠 What is this project?

This project implements a **RAG (Retrieval Augmented Generation)** Q&A system. You can upload your own documents, and the system will answer questions about them — accurately, without hallucinating — by:

1. **Storing** document chunks as vectors in the **Endee vector database**
2. **Retrieving** the most relevant chunks using vector similarity search
3. **Generating** grounded answers using a Large Language Model (LLM)

---

## 🏗️ System Architecture

```
Your Documents (.txt)
        │
        ▼
 ┌─────────────────┐
 │  Text Chunker   │  Split docs into 300-word overlapping chunks
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │ Embedding Model │  all-MiniLM-L6-v2 → 384-dim vectors
 │ (local / free)  │
 └────────┬────────┘
          │
          ▼
 ┌─────────────────┐
 │     ENDEE       │  Store vectors + metadata
 │ Vector Database │  (runs locally via Docker)
 └────────┬────────┘
          │  (at query time)
          ▼
 ┌─────────────────┐       ┌─────────────┐
 │  User Question  │──────▶│   Endee     │ Vector similarity search
 └─────────────────┘       │   Query     │ Returns top-K chunks
                           └──────┬──────┘
                                  │
                                  ▼
                         ┌─────────────────┐
                         │   LLM (Gemini)  │ Generate answer from context
                         └────────┬────────┘
                                  │
                                  ▼
                            ✅ Final Answer
```

---

## 🚀 How to Run This Project

### Prerequisites
- Python 3.9 or higher
- Docker & Docker Compose installed
- A free Gemini API key from [aistudio.google.com](https://aistudio.google.com)

---

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-endee-project.git
cd rag-endee-project
```

---

### Step 2: Start Endee Vector Database

```bash
docker compose up -d
```

Verify it's running:
```bash
docker ps
```

You should see `endee-server` running. Open http://localhost:8080 to see the Endee dashboard.

---

### Step 3: Install Python Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4: Set Your API Key

```bash
# On Linux/macOS:
export GEMINI_API_KEY="your-gemini-api-key-here"

# On Windows (Command Prompt):
set GEMINI_API_KEY=your-gemini-api-key-here
```

> **Free Gemini API key:** Visit https://aistudio.google.com → Get API Key → It's free!

---

### Step 5: Add Your Documents

Put any `.txt` files you want to search through in the `sample_docs/` folder.

Three example documents are already included:
- `artificial_intelligence.txt` — Intro to AI
- `vector_databases.txt` — What are vector databases
- `rag_explained.txt` — How RAG works

---

### Step 6: Run the App

```bash
python rag_app.py
```

On first run, it will:
1. Create an index in Endee
2. Load and embed all your documents
3. Upload vectors to Endee
4. Start an interactive Q&A loop

**Example session:**
```
You: What is RAG?
🔍 Searching Endee for relevant context...
📎 Found 3 relevant chunks
🤖 Generating answer with LLM...

💡 Answer:
RAG stands for Retrieval Augmented Generation. It combines information retrieval
with text generation. It first retrieves relevant documents from a knowledge base
and then uses them as context to generate accurate, grounded answers...
```

---

## 📁 Project Structure

```
rag-endee-project/
│
├── rag_app.py             ← Main application (all the logic)
├── requirements.txt       ← Python dependencies
├── docker-compose.yml     ← Starts the Endee server
├── README.md              ← This file
│
└── sample_docs/           ← Put your .txt documents here
    ├── artificial_intelligence.txt
    ├── vector_databases.txt
    └── rag_explained.txt
```

---

## 🛠️ How Endee is Used

| Step | Endee Operation | Code |
|------|----------------|------|
| Setup | Create an index | `client.create_index(name=..., dimension=384)` |
| Ingest | Upload vectors with metadata | `index.upsert([{id, vector, meta}])` |
| Query | Find similar vectors | `index.query(vector=..., top_k=3)` |
| Read | Retrieve stored text from metadata | `result["meta"]["text"]` |

Endee stores:
- **Vector** (384 numbers) — used for similarity search
- **Metadata** — original text, filename, chunk index

---

## 🔧 Configuration

In `rag_app.py`, you can change these settings:

```python
INDEX_NAME  = "rag_documents"  # Name of the Endee index
DIMENSION   = 384              # Must match the embedding model
TOP_K       = 3                # Number of chunks to retrieve
```

---

## 🧩 Tech Stack

| Component | Technology |
|-----------|-----------|
| Vector Database | [Endee](https://endee.io) |
| Embedding Model | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (free, local) |
| LLM | Google Gemini 1.5 Flash (free tier) |
| Language | Python 3.9+ |
| Deployment | Docker (for Endee server) |

---

## 💡 Key Concepts Demonstrated

- **Vector Embeddings** — Converting text to numbers for semantic search
- **Chunking with Overlap** — Splitting documents to preserve context
- **Cosine Similarity Search** — Finding semantically similar content
- **RAG Pipeline** — Retrieve → Augment → Generate
- **Metadata Filtering** — Storing and reading text alongside vectors

---

## 📊 Example Questions to Try

Once running, try asking:
- *"What is machine learning?"*
- *"How does Endee compare to other vector databases?"*
- *"What are the steps in a RAG pipeline?"*
- *"What is cosine similarity?"*
- *"What are ethical concerns in AI?"*

---

## 🙏 Acknowledgements

- [Endee.io](https://endee.io) — Open-source vector database
- [Sentence Transformers](https://www.sbert.net/) — Free embedding models
- [Google Gemini](https://ai.google.dev/) — Free LLM API

---

## 📄 License

MIT License — Free to use and modify.
