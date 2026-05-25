import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.agent import VoiceAgent
from app.routes.tts_routes import router as tts_router
from app.routes.ingest_routes import router as ingest_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Voice Agent API",
    description="RAG-powered voice agent with local TTS",
    version="0.1.0",
)

# CORS — adjust origins for your frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(tts_router)
app.include_router(ingest_router)

# Serve the test client
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.websocket("/ws/voice")
async def voice_endpoint(websocket: WebSocket):
    """
    WebSocket voice agent endpoint.

    Protocol:
        Client sends:  binary frame (audio bytes, webm/opus from MediaRecorder)
        Server sends:  text frame (JSON: {user, assistant} or {error})
                       then binary frame (WAV audio response)
    """
    await websocket.accept()
    agent = VoiceAgent()
    logger.info("Voice session started")

    try:
        while True:
            # Receive audio from client
            audio_bytes = await websocket.receive_bytes()
            logger.info(f"Received {len(audio_bytes)} bytes of audio")

            try:
                audio_out, user_text, assistant_text = await agent.process_turn(
                    audio_bytes
                )

                # Send transcript as JSON text frame
                await websocket.send_text(
                    json.dumps({
                        "type": "transcript",
                        "user": user_text,
                        "assistant": assistant_text,
                    })
                )

                # Send audio response as binary frame
                await websocket.send_bytes(audio_out)

            except ValueError as e:
                await websocket.send_text(
                    json.dumps({"type": "error", "error": str(e)})
                )
            except Exception as e:
                logger.error(f"Turn processing error: {e}", exc_info=True)
                await websocket.send_text(
                    json.dumps({"type": "error", "error": "Failed to process audio"})
                )

    except WebSocketDisconnect:
        logger.info("Voice session ended")
