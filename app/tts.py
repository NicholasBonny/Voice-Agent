import io
import wave
from piper import PiperVoice
from app.config import settings


class LocalTTS:
    """
    Piper TTS wrapper. Loads an ONNX voice model once
    and synthesizes text to WAV bytes on each call.
    """

    def __init__(self, model_path: str | None = None):
        model_path = model_path or settings.piper_model_path
        self.voice = PiperVoice.load(model_path)

    def synthesize(self, text: str) -> bytes:
        """Convert text to WAV audio bytes."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        buffer.seek(0)
        return buffer.read()


# Singleton — loaded once at startup
tts_engine = LocalTTS()