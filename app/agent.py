import logging
from app.stt import transcribe
from app.llm import chat_with_rag
from app.tts import tts_engine

logger = logging.getLogger(__name__)


class VoiceAgent:
    """
    Manages a single voice conversation session.
    Supports bilingual: English + Luganda.
    Supports both voice and text input.
    """

    def __init__(self, max_history: int = 20):
        self.history: list[dict] = []
        self.max_history = max_history
        self.language: str = "en"

    def set_language(self, language: str):
        self.language = language
        logger.info(f"Language set to: {language}")

    async def process_turn(self, audio_bytes: bytes) -> tuple[bytes, str, str]:
        """Full voice pipeline: Audio → STT → RAG + LLM → TTS → Audio."""
        result = await transcribe(audio_bytes, language=self.language)
        user_text = result["text"]
        language = result["language"]

        if not user_text:
            raise ValueError("Could not transcribe audio — empty result")

        logger.info(f"User [{language}]: {user_text}")

        self.history.append({"role": "user", "content": user_text})
        assistant_text = await chat_with_rag(self.history, language=language)
        self.history.append({"role": "assistant", "content": assistant_text})

        logger.info(f"Assistant [{language}]: {assistant_text}")
        self._trim_history()

        audio_out = tts_engine.synthesize(assistant_text, language=language)
        return audio_out, user_text, assistant_text

    async def process_text(self, user_text: str, language: str = "en") -> tuple[bytes, str]:
        """Text pipeline: skip STT → RAG + LLM → TTS → Audio."""
        logger.info(f"Text [{language}]: {user_text}")

        self.history.append({"role": "user", "content": user_text})
        assistant_text = await chat_with_rag(self.history, language=language)
        self.history.append({"role": "assistant", "content": assistant_text})

        logger.info(f"Assistant [{language}]: {assistant_text}")
        self._trim_history()

        audio_out = tts_engine.synthesize(assistant_text, language=language)
        return audio_out, assistant_text

    def _trim_history(self):
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def reset(self):
        self.history = []