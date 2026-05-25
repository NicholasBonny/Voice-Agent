from fastapi import APIRouter
from fastapi.responses import Response
from pydantic import BaseModel
from app.tts import tts_engine

router = APIRouter(prefix="/api/tts", tags=["tts"])


class TTSRequest(BaseModel):
    text: str


@router.post("/synthesize")
async def synthesize(req: TTSRequest):
    """
    Standalone TTS endpoint.
    POST {"text": "Hello world"} → returns audio/wav bytes.

    Useful for integrating TTS into your existing app
    without going through the full voice agent pipeline.
    """
    audio_bytes = tts_engine.synthesize(req.text)
    return Response(content=audio_bytes, media_type="audio/wav")
