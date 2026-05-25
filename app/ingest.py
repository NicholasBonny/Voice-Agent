import uuid
from app.embeddings import embed_batch
from app.vectorstore import index
from app.config import settings


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping word-level chunks."""
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


def ingest_document(content: str, metadata: dict | None = None) -> int:
    """
    Chunk a document, embed all chunks, and upsert to Pinecone.
    Returns the number of chunks stored.
    """
    metadata = metadata or {}
    chunks = chunk_text(content)
    vectors = embed_batch(chunks)

    # Build Pinecone upsert records
    records = []
    for chunk, vector in zip(chunks, vectors):
        record_id = str(uuid.uuid4())
        record_metadata = {
            **metadata,
            "content": chunk,  # store raw text in metadata for retrieval
        }
        records.append((record_id, vector, record_metadata))

    # Upsert in batches of 100 (Pinecone limit)
    batch_size = 100
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        index.upsert(vectors=batch)

    return len(records)


def ingest_chunks(chunks: list[str], shared_metadata: dict | None = None) -> int:
    """
    Ingest pre-chunked text (useful if you handle your own splitting).
    """
    shared_metadata = shared_metadata or {}
    vectors = embed_batch(chunks)

    records = []
    for chunk, vector in zip(chunks, vectors):
        record_id = str(uuid.uuid4())
        record_metadata = {**shared_metadata, "content": chunk}
        records.append((record_id, vector, record_metadata))

    batch_size = 100
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        index.upsert(vectors=batch)

    return len(records)
