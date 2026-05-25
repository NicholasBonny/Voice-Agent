import logging
from app.stt import transcribe
from app.llm import chat_with_rag
from app.tts import tts_engine

logger = logging.getLogger(__name__)


class VoiceAgent:
    """
    Manages a single voice conversation session.
    One instance per WebSocket connection.

    Pipeline: Audio In → STT → RAG + LLM → TTS → Audio Out
    """

    def __init__(self, max_history: int = 20):
        self.history: list[dict] = []
        self.max_history = max_history

    async def process_turn(self, audio_bytes: bytes) -> tuple[bytes, str, str]:
        """
        Process one conversation turn.

        Args:
            audio_bytes: Raw audio from the client mic.

        Returns:
            Tuple of (wav_audio_bytes, user_text, assistant_text)
        """
        # 1. Transcribe speech to text
        user_text = await transcribe(audio_bytes)
        if not user_text:
            raise ValueError("Could not transcribe audio — empty result")

        logger.info(f"User said: {user_text}")

        # 2. Add user message and get RAG-augmented response
        self.history.append({"role": "user", "content": user_text})
        assistant_text = await chat_with_rag(self.history)
        self.history.append({"role": "assistant", "content": assistant_text})

        logger.info(f"Assistant: {assistant_text}")

        # 3. Trim history to avoid unbounded growth
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

        # 4. Synthesize response to speech
        audio_out = tts_engine.synthesize(assistant_text)

        return audio_out, user_text, assistant_text

    def reset(self):
        """Clear conversation history."""
        self.history = []
