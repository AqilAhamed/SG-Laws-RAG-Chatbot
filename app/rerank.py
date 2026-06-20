"""
app/rerank.py
Cross-encoder reranker -- rescores retrieved chunks against the query.
Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (free, local, ~80 MB)

Why reranking?
  Bi-encoder embeddings compress a chunk into a fixed vector (fast but lossy).
  The cross-encoder reads the FULL query + chunk together and directly scores
  relevance -- much more accurate, worth the extra ~200ms per query.
"""
from sentence_transformers import CrossEncoder

_model = None


def get_reranker():
    global _model
    if _model is None:
        print("[Rerank] Loading cross-encoder model ...")
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
    return _model


def rerank(query: str, docs: list, top_k: int = 4) -> list:
    """
    Score each doc against the query, return top_k as (score, doc) tuples.
    Args:
        query:  The user question
        docs:   List of LangChain Document objects
        top_k:  How many to return
    Returns:
        List of (score, Document) sorted by score descending
    """
    model  = get_reranker()
    pairs  = [(query, doc.page_content[:512]) for doc in docs]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return ranked[:top_k]
