import httpx
from app.config import settings

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def detect_audio_format(audio_bytes: bytes) -> tuple[str, str]:
    """
    Detect audio format from file header bytes.
    Returns (filename, mime_type).
    """
    header = audio_bytes[:12]

    # WebM (browser MediaRecorder)
    if header[:4] == b'\x1a\x45\xdf\xa3':
        return "recording.webm", "audio/webm"

    # MP4/M4A (React Native on iOS/Android)
    if b'ftyp' in header[:12]:
        return "recording.m4a", "audio/mp4"

    # WAV
    if header[:4] == b'RIFF':
        return "recording.wav", "audio/wav"

    # OGG
    if header[:4] == b'OggS':
        return "recording.ogg", "audio/ogg"

    # Default — Whisper will try to detect
    return "recording.webm", "audio/webm"


async def transcribe(audio_bytes: bytes) -> str:
    """
    Send audio bytes to Groq's Whisper endpoint.
    Auto-detects format from mobile (m4a) or browser (webm).
    """
    filename, mime_type = detect_audio_format(audio_bytes)

    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    files = {"file": (filename, audio_bytes, mime_type)}
    data = {
        "model": "whisper-large-v3",
        "response_format": "text",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            GROQ_STT_URL,
            headers=headers,
            files=files,
            data=data,
        )
        response.raise_for_status()
        return response.text.strip()