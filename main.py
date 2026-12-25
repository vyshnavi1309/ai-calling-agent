from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from agent import load_data, run_call_turn, start_outbound_call

app = FastAPI(title="BrightSmile AI Calling Agent")
STATIC_DIR = Path(__file__).parent / "static"


class CallTurnRequest(BaseModel):
    history: List[dict] = []
    user_message: str
    active_patient: Optional[str] = None


class OutboundRequest(BaseModel):
    appointment_id: str


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/data")
def get_data():
    return load_data()


@app.post("/api/call/turn")
def call_turn(req: CallTurnRequest):
    return run_call_turn(req.history, req.user_message, req.active_patient)


@app.post("/api/call/outbound")
def outbound_call(req: OutboundRequest):
    return start_outbound_call(req.appointment_id)


@app.post("/twilio/voice")
def twilio_voice_stub():
    """Optional real phone webhook stub for Twilio + ngrok."""
    twiml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say>Hello, you have reached BrightSmile Dental Clinic AI Receptionist. How can I help you today?</Say>
</Response>"""
    return Response(content=twiml, media_type="application/xml")