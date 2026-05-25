from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Groq handles both STT (Whisper) and LLM
    groq_api_key: str = ""

    # Pinecone vector DB
    pinecone_api_key: str = ""
    pinecone_index_name: str = "voice-agent-kb"

    # Piper TTS
    piper_model_path: str = "models/en_US-lessac-medium.onnx"

    # LLM config
    llm_model: str = "llama-3.3-70b-versatile"
    llm_max_tokens: int = 200
    llm_temperature: float = 0.3

    # RAG config
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    rag_top_k: int = 5
    rag_score_threshold: float = 0.3
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Agent
    system_prompt: str = (
        "You are a helpful voice assistant. "
        "Answer questions using ONLY the provided context. "
        "If the context doesn't contain the answer, say you don't have that information. "
        "Keep responses to 1-3 sentences since they will be spoken aloud."
    )

    class Config:
        env_file = ".env"


settings = Settings()
