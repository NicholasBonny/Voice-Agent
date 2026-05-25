from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from app.ingest import ingest_document

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class TextIngestRequest(BaseModel):
    content: str
    source: str | None = None
    category: str | None = None


@router.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    """
    Upload a text file to the knowledge base.
    Supports .txt, .md, .csv — anything UTF-8 readable.
    """
    try:
        raw = await file.read()
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be UTF-8 text")

    metadata = {
        "source": file.filename,
        "type": "file",
    }

    count = ingest_document(content, metadata)
    return {"status": "ok", "filename": file.filename, "chunks_stored": count}


@router.post("/ingest/text")
async def ingest_text(req: TextIngestRequest):
    """
    Ingest raw text directly into the knowledge base.
    Useful for adding FAQs, product descriptions, policies, etc.
    """
    metadata = {
        "source": req.source or "manual",
        "category": req.category or "general",
        "type": "text",
    }

    count = ingest_document(req.content, metadata)
    return {"status": "ok", "chunks_stored": count}
