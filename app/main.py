import os
import json
import asyncio
from urllib.parse import urlencode

import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.websockets import WebSocketState
from google import genai
from google.genai import types
from supabase import create_client

load_dotenv()

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase = None

if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    print("Supabase connected successfully!")
else:
    print("Supabase credentials not configured.")


class TranscriptRequest(BaseModel):
    transcript: str

class MeetingCreateRequest(BaseModel):
    title: str
    transcript: str
    meeting_notes: dict
    source: str = "mic"
    duration_seconds: int = 0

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


@app.post("/api/summarize")
async def summarize_meeting(request: TranscriptRequest):
    if not gemini_client:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    transcript = request.transcript.strip()

    if not transcript:
        raise HTTPException(
            status_code=400,
            detail="Transcript cannot be empty."
        )

    prompt = f"""
    You are Vinxa, an AI meeting assistant.

    Analyze the following meeting transcript and generate
    clear, professional meeting notes.

    Return valid JSON with exactly these keys:

    {{
        "meeting_summary": "A concise summary of the meeting",
        "key_points": ["Important discussion points"],
        "decisions": ["Decisions made during the meeting"],
        "action_items": [
            {{
                "task": "Task description",
                "owner": "Responsible person or null",
                "deadline": "Deadline or null"
            }}
        ],
        "conclusion": "Overall conclusion of the meeting"
    }}

    Do not invent information. If something is not mentioned,
    use null or an empty array as appropriate.

    MEETING TRANSCRIPT:
    {transcript}
    """

    try:
        models_to_try = [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash"
        ]

        response = None

        for model_name in models_to_try:
            try:
                print(f"Trying Gemini model: {model_name}")

                response = await asyncio.to_thread(
                    gemini_client.models.generate_content,
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )

                print(f"Successfully generated notes using {model_name}")
                break

            except Exception as model_error:
                print(f"{model_name} failed: {model_error}")

        if response is None:
            raise Exception("All Gemini models failed.")

        meeting_notes = json.loads(response.text)

        return {
            "success": True,
            "meeting_notes": meeting_notes
        }

    except Exception as e:
        print(f"Gemini summarization error: {type(e).__name__}: {e}")

        raise HTTPException(
            status_code=502,
            detail="Could not generate meeting notes. Please try again."
        )


@app.post("/api/meetings")
def save_meeting(request: MeetingCreateRequest):

    if not supabase:
        raise HTTPException(
            status_code=500,
            detail="Supabase is not connected."
        )

    try:
        meeting_data = {
            "title": request.title,
            "transcript": request.transcript,
            "meeting_notes": request.meeting_notes,
            "source": request.source,
            "duration_seconds": request.duration_seconds
        }

        response = (
            supabase
            .table("meetings")
            .insert(meeting_data)
            .execute()
        )

        return {
            "success": True,
            "message": "Meeting saved successfully.",
            "meeting": response.data[0]
        }

    except Exception as e:
        print(f"Meeting save error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Could not save meeting."
        )    

@app.get("/api/meetings")
def get_meetings():

    if not supabase:
        raise HTTPException(
            status_code=500,
            detail="Supabase is not connected."
        )

    try:
        response = (
            supabase
            .table("meetings")
            .select("*")
            .order("created_at", desc=True)
            .execute()
        )

        return {
            "success": True,
            "meetings": response.data
        }

    except Exception as e:
        print(f"Fetch meetings error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Could not fetch meetings."
        )


@app.delete("/api/meetings/{meeting_id}")
def delete_meeting(meeting_id: str):

    if not supabase:
        raise HTTPException(
            status_code=500,
            detail="Supabase is not connected."
        )

    try:
        # Check whether the meeting exists
        existing_meeting = (
            supabase
            .table("meetings")
            .select("id")
            .eq("id", meeting_id)
            .execute()
        )

        if not existing_meeting.data:
            raise HTTPException(
                status_code=404,
                detail="Meeting not found."
            )

        # Delete the meeting
        supabase.table("meetings").delete().eq(
            "id", meeting_id
        ).execute()

        return {
            "success": True,
            "message": "Meeting deleted successfully."
        }

    except HTTPException:
        raise

    except Exception as e:
        print(f"Delete meeting error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Could not delete meeting."
        )

@app.get("/api/meetings/{meeting_id}")
def get_meeting(meeting_id: str):

    if not supabase:
        raise HTTPException(
            status_code=500,
            detail="Supabase is not connected."
        )

    try:
        response = (
            supabase
            .table("meetings")
            .select("*")
            .eq("id", meeting_id)
            .execute()
        )

        if not response.data:
            raise HTTPException(
                status_code=404,
                detail="Meeting not found."
            )

        return {
            "success": True,
            "meeting": response.data[0]
        }

    except HTTPException:
        raise

    except Exception as e:
        print(f"Fetch meeting error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Could not fetch meeting."
        )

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
        "diarize": "true"
    })

    deepgram_url = f"wss://api.deepgram.com/v1/listen?{params}"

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
                    try:
                        await deepgram_ws.send(json.dumps({
                            "type": "CloseStream"
                        }))
                    except Exception:
                        pass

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