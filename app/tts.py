import io
import wave
import logging

import torch
import numpy as np
from piper import PiperVoice
from transformers import VitsModel, AutoTokenizer
from app.config import settings

logger = logging.getLogger(__name__)


class PiperTTS:
    """Piper TTS for English."""

    def __init__(self, model_path: str | None = None):
        model_path = model_path or settings.piper_model_path
        self.voice = PiperVoice.load(model_path)
        logger.info(f"Piper English TTS loaded: {model_path}")

    def synthesize(self, text: str) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            self.voice.synthesize_wav(text, wf)
        buffer.seek(0)
        return buffer.read()


class LugandaTTS:
    """Meta MMS-TTS for Luganda (VITS architecture, ~39MB, no NeMo needed)."""

    def __init__(self):
        model_name = "facebook/mms-tts-lug"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading Luganda TTS: {model_name}")
        self.model = VitsModel.from_pretrained(model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.sample_rate = self.model.config.sampling_rate
        logger.info("Luganda MMS-TTS ready")

    def synthesize(self, text: str) -> bytes:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.model(**inputs).waveform[0]

        audio_np = output.cpu().float().numpy()
        audio_int16 = (audio_np * 32767).astype(np.int16)

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())

        buffer.seek(0)
        return buffer.read()


class MultilingualTTS:
    """
    Routes TTS by language:
        English → Piper (fast, local ONNX)
        Luganda → MMS-TTS VITS
    """

    def __init__(self):
        logger.info("Loading English TTS (Piper)...")
        self.english = PiperTTS()

        logger.info("Loading Luganda TTS (MMS-TTS)...")
        self.luganda = LugandaTTS()

    def synthesize(self, text: str, language: str = "en") -> bytes:
        if language in ("lg", "lug", "luganda"):
            logger.info(f"TTS [Luganda]: {text[:60]}...")
            return self.luganda.synthesize(text)
        else:
            logger.info(f"TTS [English]: {text[:60]}...")
            return self.english.synthesize(text)


tts_engine = MultilingualTTS()