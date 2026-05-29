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

app = FastAPI(title="Voice Agent API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tts_router)
app.include_router(ingest_router)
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
        Client sends:
            - text: {"type": "set_language", "language": "en"|"lg"}
            - text: {"type": "text_message", "text": "...", "language": "en"|"lg"}
            - binary: audio bytes

        Server sends:
            - text: {"type": "transcript", "user": ..., "assistant": ..., "language": ...}
            - binary: WAV audio response
    """
    await websocket.accept()
    agent = VoiceAgent()
    logger.info("Voice session started")

    try:
        while True:
            message = await websocket.receive()

            # Text frame
            if "text" in message:
                try:
                    data = json.loads(message["text"])
                    msg_type = data.get("type")

                    # Language toggle
                    if msg_type == "set_language":
                        agent.set_language(data["language"])
                        await websocket.send_text(json.dumps({
                            "type": "language_set",
                            "language": data["language"],
                        }))
                        continue

                    # Text message — skip STT, go straight to LLM + TTS
                    if msg_type == "text_message":
                        user_text = data.get("text", "").strip()
                        lang = data.get("language", agent.language)

                        if not user_text:
                            continue

                        logger.info(f"Text input [{lang}]: {user_text}")

                        try:
                            audio_out, assistant_text = await agent.process_text(
                                user_text, language=lang
                            )

                            await websocket.send_text(json.dumps({
                                "type": "transcript",
                                "user": user_text,
                                "assistant": assistant_text,
                                "language": lang,
                            }))

                            await websocket.send_bytes(audio_out)

                        except Exception as e:
                            logger.error(f"Text processing error: {e}", exc_info=True)
                            await websocket.send_text(json.dumps({
                                "type": "error",
                                "error": str(e),
                            }))
                        continue

                except (json.JSONDecodeError, KeyError):
                    pass
                continue

            # Binary frame — audio
            if "bytes" in message:
                audio_bytes = message["bytes"]
                logger.info(f"Received {len(audio_bytes)} bytes [{agent.language}]")

                try:
                    audio_out, user_text, assistant_text = await agent.process_turn(
                        audio_bytes
                    )

                    await websocket.send_text(json.dumps({
                        "type": "transcript",
                        "user": user_text,
                        "assistant": assistant_text,
                        "language": agent.language,
                    }))

                    await websocket.send_bytes(audio_out)

                except ValueError as e:
                    await websocket.send_text(
                        json.dumps({"type": "error", "error": str(e)})
                    )
                except Exception as e:
                    logger.error(f"Turn error: {e}", exc_info=True)
                    await websocket.send_text(
                        json.dumps({"type": "error", "error": "Failed to process audio"})
                    )

    except WebSocketDisconnect:
        logger.info("Voice session ended")