
import os
import json
import asyncio
from urllib.parse import urlencode

import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

app = FastAPI(
    title="Vinxa API",
    description="AI-powered meeting assistant backend",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to Vinxa API!",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "vinxa-backend"
    }


@app.websocket("/ws/transcribe")
async def transcribe(websocket: WebSocket):
    await websocket.accept()

    if not DEEPGRAM_API_KEY:
        await websocket.send_json({
            "type": "error",
            "message": "Deepgram API key is not configured."
        })
        await websocket.close()
        return

    params = urlencode({
        "model": "nova-3",
        "language": "en-US",
        "smart_format": "true",
        "interim_results": "true",
        "punctuate": "true",
        "endpointing": "300",
        "diarize_model": "latest"
    })

    deepgram_url = (
        f"wss://api.deepgram.com/v1/listen?{params}"
    )

    try:
        print("Connecting to Deepgram...")
        async with websockets.connect(
            deepgram_url,
            additional_headers={
                "Authorization": f"Token {DEEPGRAM_API_KEY}"
            },
            max_size=None
        ) as deepgram_ws:
            print("Deepgram connected successfully!")
            await websocket.send_json({
                "type": "connected",
                "message": "Connected to Deepgram successfully."
            })

            async def forward_audio():
                try:
                    while True:
                        data = await websocket.receive()

                        if data["type"] == "websocket.disconnect":
                            break

                        if data.get("bytes"):
                         print("Audio received from frontend:", len(data["bytes"]), "bytes")
                         await deepgram_ws.send(data["bytes"])

                        elif data.get("text") == "stop":
                            break

                except WebSocketDisconnect:
                    pass
                finally:
                    print("Sending CloseStream to Deepgram...")
                    await deepgram_ws.send(json.dumps({
                        "type": "CloseStream"
                    }))

            async def forward_transcripts():
                try:
                    async for message in deepgram_ws:
                        print("Message received from Deepgram:", message)
                        await websocket.send_text(message)
                except (WebSocketDisconnect, RuntimeError):
                    pass

            await asyncio.gather(
                forward_audio(),
                forward_transcripts()
            )

    
    except Exception as e:
        print(f"Deepgram connection error: {type(e).__name__}: {e}")

        try:
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_json({
                    "type": "error",
                    "message": "Could not connect to Deepgram. Check your API key and backend logs."
                })
                await websocket.close()
        except Exception as send_error:
            print(f"Could not send error to frontend: {send_error}")

