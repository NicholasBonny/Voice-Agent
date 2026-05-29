import io
import logging

import httpx
import torch
import numpy as np
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from app.config import settings

logger = logging.getLogger(__name__)

GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

# ─── Luganda Whisper (lazy-loaded) ────────────────────────
_lug_processor = None
_lug_model = None


def _load_luganda_whisper():
    global _lug_processor, _lug_model
    if _lug_model is not None:
        return

    model_id = "allandclive/whisper-tiny-luganda-v2"
    logger.info(f"Loading Luganda Whisper: {model_id}")
    _lug_processor = WhisperProcessor.from_pretrained(model_id)
    _lug_model = WhisperForConditionalGeneration.from_pretrained(model_id)
    _lug_model.eval()
    logger.info("Luganda Whisper ready")


def _audio_bytes_to_array(audio_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    """Convert audio bytes (m4a, wav, webm, ogg) to 16kHz float32 numpy array."""
    import tempfile
    import os

    # Detect extension for torchaudio format detection
    header = audio_bytes[:12]
    if header[:4] == b'RIFF':
        ext = '.wav'
    elif b'ftyp' in header[:12]:
        ext = '.m4a'
    elif header[:4] == b'OggS':
        ext = '.ogg'
    else:
        ext = '.webm'

    # Write to temp file — torchaudio needs a file path to detect format
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        audio, sr = torchaudio.load(tmp_path)

        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)

        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            audio = resampler(audio)

        return audio.squeeze().numpy()
    finally:
        os.unlink(tmp_path)


# ─── Audio format detection (for Groq) ───────────────────
def detect_audio_format(audio_bytes: bytes) -> tuple[str, str]:
    header = audio_bytes[:12]
    if header[:4] == b'\x1a\x45\xdf\xa3':
        return "recording.webm", "audio/webm"
    if b'ftyp' in header[:12]:
        return "recording.m4a", "audio/mp4"
    if header[:4] == b'RIFF':
        return "recording.wav", "audio/wav"
    if header[:4] == b'OggS':
        return "recording.ogg", "audio/ogg"
    return "recording.webm", "audio/webm"


# ─── Public API ───────────────────────────────────────────
async def transcribe(audio_bytes: bytes, language: str = "en") -> dict:
    """
    Route STT by language:
        English → Groq Whisper (fast cloud API)
        Luganda → allandclive/whisper-tiny-luganda-v2 (local)
    """
    if language in ("lg", "lug", "luganda"):
        return await _transcribe_luganda(audio_bytes)
    return await _transcribe_groq(audio_bytes, language)


async def _transcribe_groq(audio_bytes: bytes, language: str) -> dict:
    """English STT via Groq Whisper."""
    filename, mime_type = detect_audio_format(audio_bytes)
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    files = {"file": (filename, audio_bytes, mime_type)}
    data = {
        "model": "whisper-large-v3",
        "response_format": "text",
        "language": language,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            GROQ_STT_URL, headers=headers, files=files, data=data,
        )
        response.raise_for_status()
        return {"text": response.text.strip(), "language": language}


async def _transcribe_luganda(audio_bytes: bytes) -> dict:
    """Luganda STT via fine-tuned Whisper-tiny."""
    _load_luganda_whisper()

    logger.info("Transcribing Luganda with whisper-tiny-luganda-v2...")
    audio_array = _audio_bytes_to_array(audio_bytes, target_sr=16000)

    input_features = _lug_processor(
        audio_array, sampling_rate=16000, return_tensors="pt"
    ).input_features

    with torch.no_grad():
        predicted_ids = _lug_model.generate(input_features)

    text = _lug_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    logger.info(f"Luganda STT result: {text}")

    return {"text": text.strip(), "language": "lg"}