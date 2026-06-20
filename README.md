# SG Laws RAG — Singapore Legal Assistant

A production-style Retrieval-Augmented Generation (RAG) chatbot that lets you ask natural
language questions about Singapore statutes and legislation. Built on FastAPI, ChromaDB,
LangChain LCEL, and a local HuggingFace cross-encoder reranker.

Domain: All 500+ current Acts from Singapore Statutes Online (sso.agc.gov.sg)
by the Attorney-General's Chambers.

---

## Architecture

```
User Question
     |
     v
 Embedding Model          <-- sentence-transformers/all-MiniLM-L6-v2 (free, local)
     |
     v
 ChromaDB MMR Retrieval   -->  top 12 candidate chunks (diverse, non-duplicate)
     |
     v
 Cross-Encoder Reranker   -->  top 4 most relevant chunks
     |
     v
 LLM (Ollama/OpenAI)      -->  grounded answer
     |
     v
 FastAPI JSON response + source citations with links
```

### How This Differs From Basic RAG

| Feature         | Basic RAG               | This Project                               |
|-----------------|-------------------------|--------------------------------------------|
| Vector search   | Cosine similarity       | MMR — prevents duplicate chunks            |
| Source ranking  | Raw similarity score    | Cross-encoder reranker — true relevance    |
| Storage         | FAISS flat file         | ChromaDB — persistent, queryable           |
| Serving         | CLI script              | FastAPI REST API with proper endpoints     |
| Frontend        | Terminal output         | Full chat UI, source panel, dark mode      |
| Data pipeline   | Hardcoded text files    | Web scraper -> fresh Acts from AGC         |

---

## Project Structure

```
sg-laws-rag/
|
├── app/
|   ├── main.py              <- FastAPI server — run this to start
|   ├── rag.py               <- Core pipeline: retrieve -> rerank -> generate
|   ├── rerank.py            <- Cross-encoder reranker module
|   ├── ingest.py            <- Build the ChromaDB vector index
|   └── templates/
|       └── index.html       <- Chat UI (dark/light mode, source panel)
|
├── scraper/
|   └── scrape_acts.py       <- Crawl sso.agc.gov.sg, save acts as JSON
|
├── data/
|   └── acts/                <- Scraped act JSON files (auto-created, git-ignored)
|
├── vectorstore/             <- ChromaDB database (auto-created, git-ignored)
|
├── .env.example             <- Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Run (Full Guide)

### Step 1 — Python virtual environment

```bash
# Navigate to the project folder
cd sg-laws-rag

# Create a virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate          # Windows CMD / PowerShell
source venv/bin/activate        # macOS / Linux / Git Bash
```

You should see (venv) in your terminal prompt.

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

This downloads:
- LangChain, ChromaDB, FastAPI, uvicorn
- sentence-transformers (embedding model + reranker, ~170 MB total)
- requests, BeautifulSoup4 (scraper)

First install takes 3-8 minutes depending on your internet speed.

### Step 3 — Choose your LLM

You have two options:

OPTION A: Ollama (recommended — free, runs locally, no internet needed at query time)
```bash
# 1. Install Ollama from https://ollama.com (Windows/Mac/Linux installer)
# 2. Open a NEW terminal and run:
ollama pull llama3

# Keep Ollama running in the background — it starts automatically
# No .env file needed. The app auto-detects Ollama when OPENAI_API_KEY is not set.
```

OPTION B: OpenAI API
```bash
# Copy the example file
cp .env.example .env       # macOS/Linux
copy .env.example .env     # Windows

# Open .env in any text editor and set:
# OPENAI_API_KEY=sk-your-actual-key-here
```

### Step 4 — Scrape Singapore Statutes

The scraper crawls sso.agc.gov.sg and saves each Act as a JSON file in data/acts/.
It is polite (1.5s delay) and resumable (skips already-downloaded acts).

```bash
# Quick test — scrape 10 acts (~30 seconds, good for first run)
python scraper/scrape_acts.py --limit 10

# Scrape only a specific letter (e.g. C for Computer Misuse, Criminal Procedure)
python scraper/scrape_acts.py --letter C

# Full scrape — all ~523 acts (~15-25 minutes total)
python scraper/scrape_acts.py
```

Each act is saved as: data/acts/ACTCODE.json
Example: data/acts/CMA1993.json, data/acts/PDPA2012.json

### Step 5 — Build the vector index

This reads all JSON files, splits them into 1000-char chunks, embeds each chunk
using MiniLM-L6-v2, and stores everything in ChromaDB.

```bash
python app/ingest.py
```

Expected output:
```
[Ingest] Loaded 10 acts from data/acts
[Ingest] Split into 847 chunks
[Ingest] Loading embedding model ...
[Ingest] Building ChromaDB vector store ...
  Added batch 1/2
  Added batch 2/2
[Ingest] Done. 847 chunks in ChromaDB at vectorstore/
```

This takes 2-15 minutes depending on how many acts you scraped.

### Step 6 — Start the server

```bash
uvicorn app.main:app --reload --port 8000
```

Open your browser at: http://localhost:8000

The --reload flag automatically restarts the server when you change code.
Remove it in production.

---

## Using the App

1. The sidebar shows how many chunks and acts are indexed
2. Click any act in the sidebar to auto-ask about it
3. Use the example chips on the welcome screen for quick starts
4. The reranking toggle (bottom-left) turns cross-encoder reranking on/off
   — keep it ON for better quality answers
5. Each answer shows which Acts were cited — click the source link to read
   the original on sso.agc.gov.sg

---

## API Reference

### POST /api/ask
Ask a legal question.

Request body:
```json
{
  "question": "What are the penalties under the Computer Misuse Act?",
  "use_rerank": true
}
```

Response:
```json
{
  "answer": "Under the Computer Misuse Act 1993, unauthorised access...",
  "sources": [
    {
      "title": "Computer Misuse Act 1993",
      "code":  "CMA1993",
      "url":   "https://sso.agc.gov.sg/Act/CMA1993",
      "score": 9.142,
      "snippet": "Any person who knowingly causes a computer to perform..."
    }
  ]
}
```

### GET /api/status
```json
{ "ready": true, "num_chunks": 48231 }
```

### GET /api/acts
```json
{ "acts": [{ "code": "CMA1993", "title": "Computer Misuse Act 1993", "url": "..." }] }
```

### POST /api/ingest
Triggers the ingestion pipeline server-side (same as running python app/ingest.py).
Also accessible from the sidebar UI button.

---

## Key Concepts

### MMR — Maximal Marginal Relevance
Standard vector search retrieves the top-K most similar chunks. Problem: if 3 of them
come from the same paragraph of the same Act, you waste your context window with
repetition. MMR balances relevance (similar to the query) vs. diversity (different from
already-selected chunks), giving the LLM a broader view.

### Cross-Encoder Reranking
The bi-encoder MiniLM model compresses each chunk into a 384-dimension vector — fast
(pre-computed at ingest time) but lossy. The cross-encoder reads the full query AND
chunk text together and scores their relevance directly. It can't be pre-computed, but
it's far more accurate. Strategy: retrieve 12 chunks cheaply with MMR, then rerank to
the top 4 with the cross-encoder. Best of both worlds.

### ChromaDB vs FAISS
FAISS saves vectors to a flat binary file — fast search, but you must reload the whole
thing on restart, and you can't filter by metadata. ChromaDB is a proper vector database:
persistent across restarts, supports metadata filtering (e.g. "only search within Acts
starting with C"), and is production-deployable. Much better for a real project.

### LangChain LCEL
LCEL (LangChain Expression Language) lets you compose RAG pipelines as chains using the
| pipe operator: prompt | llm | output_parser. It's modular — easy to swap out the LLM
or add memory without rewriting the pipeline.

---

## Configuration

Tune these variables at the top of their files:

| File                      | Variable       | Default | What It Does                         |
|---------------------------|----------------|---------|--------------------------------------|
| app/ingest.py             | CHUNK_SIZE     | 1000    | Characters per text chunk            |
| app/ingest.py             | CHUNK_OVERLAP  | 150     | Character overlap between chunks     |
| app/rag.py                | FETCH_K        | 12      | Chunks retrieved before reranking    |
| app/rag.py                | RERANK_K       | 4       | Chunks kept after reranking          |
| scraper/scrape_acts.py    | DELAY          | 1.5     | Seconds between scraper requests     |

---

## Possible Extensions

- Hybrid search: combine BM25 keyword search + vector search (EnsembleRetriever)
- Act filtering: restrict retrieval to specific acts via ChromaDB metadata filters
- Conversation memory: add ConversationBufferMemory for follow-up questions
- Streaming responses: use FastAPI StreamingResponse + LangChain streaming
- Docker deployment: containerise with a simple Dockerfile
- Graph RAG: model legal cross-references as a knowledge graph

---

## Tech Stack

| Component       | Library / Tool                              |
|-----------------|---------------------------------------------|
| Web framework   | FastAPI + uvicorn                           |
| Vector database | ChromaDB                                    |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2      |
| Reranker        | cross-encoder/ms-marco-MiniLM-L-6-v2        |
| RAG chain       | LangChain LCEL                              |
| LLM             | Ollama (llama3) or OpenAI (gpt-3.5-turbo)   |
| Scraper         | requests + BeautifulSoup4                   |
| Frontend        | Vanilla HTML/CSS/JS (no build step needed)  |

---

## Legal Notice

MIT License. Act text sourced from Singapore Statutes Online (sso.agc.gov.sg),
copyright Attorney-General's Chambers of Singapore. For educational and research
purposes only. Do not use this tool as a substitute for professional legal advice.
