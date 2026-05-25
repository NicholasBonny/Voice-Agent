from pinecone import Pinecone, ServerlessSpec
from app.config import settings

_pc = Pinecone(api_key=settings.pinecone_api_key)


def get_or_create_index():
    """Get existing index or create a new one."""
    existing = [idx.name for idx in _pc.list_indexes()]

    if settings.pinecone_index_name not in existing:
        _pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    return _pc.Index(settings.pinecone_index_name)


index = get_or_create_index()
