from app.embeddings import embed_text
from app.vectorstore import index
from app.config import settings


def retrieve(query: str, top_k: int | None = None) -> list[dict]:
    """
    Embed the query and find the most relevant chunks
    from the Pinecone knowledge base.

    Returns a list of dicts: [{"content": str, "metadata": dict, "score": float}]
    """
    top_k = top_k or settings.rag_top_k
    query_vector = embed_text(query)

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )

    chunks = []
    for match in results.matches:
        if match.score >= settings.rag_score_threshold:
            chunks.append({
                "content": match.metadata.get("content", ""),
                "metadata": match.metadata,
                "score": match.score,
            })

    return chunks
