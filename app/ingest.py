"""
app/ingest.py
Loads scraped act JSONs, chunks them, embeds with MiniLM, stores in ChromaDB.
Run: python app/ingest.py
"""
import os, json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DATA_DIR     = os.path.join(os.path.dirname(__file__), "..", "data", "acts")
VECTOR_DIR   = os.path.join(os.path.dirname(__file__), "..", "vectorstore")
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION   = "sg_laws"
CHUNK_SIZE   = 1000
CHUNK_OVERLAP = 150


def load_acts(data_dir):
    docs  = []
    files = [f for f in sorted(os.listdir(data_dir)) if f.endswith(".json")]
    if not files:
        print("[Ingest] ERROR: No JSON files found. Run scraper first.")
        return docs
    for fname in files:
        with open(os.path.join(data_dir, fname), "r", encoding="utf-8") as f:
            act = json.load(f)
        text = act.get("text", "").strip()
        if len(text) < 100:
            continue
        docs.append(Document(
            page_content=text,
            metadata={
                "source": act.get("code", fname),
                "title":  act.get("title", "Unknown Act"),
                "url":    act.get("url", ""),
                "code":   act.get("code", "")
            }
        ))
    print(f"[Ingest] Loaded {len(docs)} acts from {data_dir}")
    return docs


def main():
    docs = load_acts(DATA_DIR)
    if not docs:
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"[Ingest] Split into {len(chunks)} chunks")

    print("[Ingest] Loading embedding model ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    print("[Ingest] Building ChromaDB vector store ...")
    os.makedirs(VECTOR_DIR, exist_ok=True)
    db = Chroma(collection_name=COLLECTION, embedding_function=embeddings, persist_directory=VECTOR_DIR)
    db.delete_collection()
    db = Chroma(collection_name=COLLECTION, embedding_function=embeddings, persist_directory=VECTOR_DIR)

    for i in range(0, len(chunks), 500):
        batch = chunks[i:i+500]
        db.add_documents(batch)
        print(f"  Added batch {i//500+1}/{(len(chunks)-1)//500+1}")

    print(f"[Ingest] Done. {len(chunks)} chunks in ChromaDB at {VECTOR_DIR}")
    print("[Ingest] Run: uvicorn app.main:app --reload --port 8000")


if __name__ == "__main__":
    main()
