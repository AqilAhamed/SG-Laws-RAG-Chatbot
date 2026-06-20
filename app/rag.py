"""
app/rag.py
Core RAG pipeline: ChromaDB MMR retrieval -> cross-encoder reranking -> LLM answer.
Imported by main.py (FastAPI).
"""
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from app.rerank import rerank

VECTOR_DIR  = os.path.join(os.path.dirname(__file__), "..", "vectorstore")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION  = "sg_laws"
FETCH_K     = 12   # how many to fetch before reranking
RERANK_K    = 4    # how many to keep after reranking
USE_OPENAI  = bool(os.environ.get("OPENAI_API_KEY"))

PROMPT = """You are a knowledgeable Singapore legal assistant with expertise in Singapore statutes.
Answer the question based ONLY on the legal context provided below.

Guidelines:
- Cite the specific Act name and section number when relevant
- If the answer spans multiple Acts, address each clearly
- Use plain English -- avoid unnecessary legal jargon
- If context does not contain enough information, say so clearly
- Never guess or invent legal information

Legal Context:
{context}

Question: {question}

Answer:"""


def _get_llm():
    if USE_OPENAI:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-3.5-turbo", temperature=0.1)
    from langchain_ollama import OllamaLLM
    return OllamaLLM(model="llama3", temperature=0.1)


_vectorstore = None
_llm         = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        embeddings   = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        _vectorstore = Chroma(
            collection_name=COLLECTION,
            embedding_function=embeddings,
            persist_directory=VECTOR_DIR
        )
    return _vectorstore


def answer_question(question: str, use_rerank: bool = True) -> dict:
    """Full RAG pipeline: retrieve -> rerank -> generate."""
    global _llm
    vs = get_vectorstore()

    # 1. MMR Retrieval
    retriever = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": FETCH_K, "fetch_k": FETCH_K * 2}
    )
    docs = retriever.invoke(question)

    # 2. Rerank
    if use_rerank and docs:
        scored = rerank(question, docs, top_k=RERANK_K)
    else:
        scored = [(1.0, d) for d in docs[:RERANK_K]]

    # 3. Build context
    context_parts = []
    for score, doc in scored:
        title = doc.metadata.get("title", "Unknown Act")
        code  = doc.metadata.get("code", "")
        url   = doc.metadata.get("url", "")
        context_parts.append(
            f"[Act: {title} ({code})]\n[Source: {url}]\n{doc.page_content}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # 4. Generate
    if _llm is None:
        _llm = _get_llm()
    prompt = PromptTemplate.from_template(PROMPT)
    chain  = prompt | _llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    # 5. Format sources for API response
    sources, seen = [], set()
    for score, doc in scored:
        code  = doc.metadata.get("code", "?")
        title = doc.metadata.get("title", "Unknown")
        url   = doc.metadata.get("url", "")
        snip  = doc.page_content[:250].replace("\n", " ").strip()
        key   = code + snip[:40]
        if key not in seen:
            seen.add(key)
            sources.append({
                "title":   title,
                "code":    code,
                "url":     url,
                "score":   round(float(score), 4),
                "snippet": snip
            })

    return {"answer": answer, "sources": sources}


def get_status() -> dict:
    try:
        vs    = get_vectorstore()
        count = vs._collection.count()
        return {"ready": count > 0, "num_chunks": count}
    except Exception:
        return {"ready": False, "num_chunks": 0}


def get_act_list() -> list:
    try:
        vs   = get_vectorstore()
        data = vs._collection.get(include=["metadatas"])
        seen, acts = set(), []
        for m in data["metadatas"]:
            code = m.get("code", "")
            if code and code not in seen:
                seen.add(code)
                acts.append({"code": code, "title": m.get("title",""), "url": m.get("url","")})
        return sorted(acts, key=lambda x: x["title"])
    except Exception:
        return []
