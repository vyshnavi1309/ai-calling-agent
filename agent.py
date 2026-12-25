import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv(override=True)

DATA_PATH = Path(__file__).parent / "dummy_data.json"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_PROMPT = """
You are Maya, a warm and concise AI phone receptionist for BrightSmile Dental Clinic.
Speak naturally in 1 to 2 short sentences (no markdown or bullet points).

Available tools (set tool_name to ONE of these, or "none"):
1. lookup_appointment (needs patient_name) - find a patient's appointment details.
2. get_available_slots (no args) - list open reschedule time slots.
3. confirm_appointment (needs appointment_id) - ACTUALLY updates status to Confirmed in the database.
4. reschedule_appointment (needs appointment_id, new_slot) - ACTUALLY updates slot & status to Rescheduled in the database.
5. log_call_outcome (needs patient_name, outcome, notes) - ONLY saves a note log; does NOT change appointment status.
6. none - send your final spoken reply_text to the caller.

Rules:
- ALWAYS call confirm_appointment (NOT log_call_outcome) when a patient confirms their appointment.
- ALWAYS call reschedule_appointment (NOT log_call_outcome) when a patient wants a new slot.
- If the appointment_id is already visible in the clinic snapshot or tool results, call confirm_appointment or reschedule_appointment IMMEDIATELY.
- When rescheduling, pick the exact matching slot string from available_slots.
- Never claim you confirmed, rescheduled, or cancelled an appointment unless that exact tool returned ok=true.
- There is NO cancel tool. If a caller asks to cancel, log a "Cancellation Requested" note and say the clinic will follow up.
- Only call log_call_outcome with call_ended=true after the real status update is already done and the caller is wrapping up.
- Once the request is completely fulfilled, set tool_name="none" and give a clear, accurate reply_text.
"""


class AgentDecision(BaseModel):
    thought: str
    tool_name: str
    patient_name: str = ""
    appointment_id: str = ""
    new_slot: str = ""
    outcome: str = ""
    notes: str = ""
    reply_text: str
    call_ended: bool = False


def load_data() -> dict:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def save_data(data: dict) -> None:
    DATA_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_tool(decision: AgentDecision) -> dict:
    data = load_data()
    name = decision.tool_name.strip().lower()

    if name == "lookup_appointment":
        query = decision.patient_name.strip().lower()
        matches = [
            a for a in data["appointments"]
            if query in a["patient_name"].lower() or query in a["id"].lower()
        ]
        if matches:
            return {"ok": True, "appointments": matches}
        return {"ok": False, "message": f"No appointment found matching '{decision.patient_name}'."}

    if name == "get_available_slots":
        return {"ok": True, "available_slots": data["available_slots"]}

    if name == "confirm_appointment":
        for apt in data["appointments"]:
            if apt["id"].lower() == decision.appointment_id.strip().lower():
                apt["status"] = "Confirmed"
                data["call_logs"].append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "patient": apt["patient_name"],
                    "action": "Confirmed",
                    "notes": f"Confirmed {apt['id']} ({apt['slot']})",
                })
                save_data(data)
                return {"ok": True, "updated": apt}
        return {"ok": False, "message": f"Appointment ID '{decision.appointment_id}' not found."}

    if name == "reschedule_appointment":
        new_slot = decision.new_slot.strip()
        if not new_slot:
            return {"ok": False, "message": "Missing new_slot."}
        for apt in data["appointments"]:
            if apt["id"].lower() == decision.appointment_id.strip().lower():
                old_slot = apt["slot"]
                apt["slot"] = new_slot
                apt["status"] = "Rescheduled"
                data["call_logs"].append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "patient": apt["patient_name"],
                    "action": "Rescheduled",
                    "notes": f"{old_slot} -> {new_slot}",
                })
                save_data(data)
                return {"ok": True, "updated": apt}
        return {"ok": False, "message": f"Appointment ID '{decision.appointment_id}' not found."}

    if name == "log_call_outcome":
        outcome_l = decision.outcome.strip().lower()
        target = next(
            (a for a in data["appointments"] if decision.patient_name.strip().lower() in a["patient_name"].lower()),
            None,
        )
        # Guardrail: prevent logging Confirmed/Rescheduled without updating the row first
        if target and "confirm" in outcome_l and target["status"] != "Confirmed":
            return {
                "ok": False,
                "error": f"Guardrail blocked: {target['id']} is still '{target['status']}'. Call confirm_appointment(appointment_id='{target['id']}') FIRST.",
            }
        neg_words = ("needs", "not ", "without", "decline", "request", "cancel")
        if target and "reschedul" in outcome_l and not any(w in outcome_l for w in neg_words) and target["status"] != "Rescheduled":
            return {
                "ok": False,
                "error": f"Guardrail blocked: {target['id']} is still '{target['status']}'. Call reschedule_appointment(appointment_id='{target['id']}', new_slot=...) FIRST.",
            }

        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "patient": decision.patient_name or "Caller",
            "action": decision.outcome or "Call Completed",
            "notes": decision.notes or "Summary saved by AI agent.",
        }
        data["call_logs"].append(entry)
        save_data(data)
        return {"ok": True, "logged": entry}

    return {"ok": True, "message": "No tool executed."}


def _call_gemini(contents: str) -> AgentDecision:
    last_err = None
    for attempt in range(3):
        try:
            res = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=AgentDecision,
                    temperature=0.2,
                ),
            )
            return AgentDecision.model_validate_json(res.text)
        except Exception as e:
            last_err = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise last_err


def start_outbound_call(appointment_id: str) -> dict:
    data = load_data()
    apt = next((a for a in data["appointments"] if a["id"] == appointment_id), None)
    if not apt:
        return {"error": "Appointment not found."}
    greeting = (
        f"Hello {apt['patient_name']}, this is Maya calling from {data['clinic_name']}. "
        f"I'm calling to confirm your {apt['service']} scheduled for {apt['slot']}. "
        "Does that time still work for you?"
    )
    return {
        "reply_text": greeting,
        "appointment": apt,
        "tool_trace": [{
            "tool": "dial_outbound",
            "thought": f"Initiating reminder call for {apt['id']} ({apt['patient_name']}).",
            "args": {"appointment_id": apt["id"], "phone": apt["phone"]},
            "result": {"ok": True, "status": "connected"},
        }],
        "data": data,
    }


def run_call_turn(history: List[dict], user_message: str, active_patient: Optional[str] = None) -> dict:
    tool_trace = []
    step_observations = []

    if not client:
        return {
            "reply_text": "GEMINI_API_KEY is missing in .env. Please add it and restart the server.",
            "tool_trace": [],
            "call_ended": False,
            "data": load_data(),
        }

    reply_text = "I'm sorry, I couldn't complete that request. Could you repeat it?"
    call_ended = False

    try:
        for _ in range(3):
            data = load_data()
            context = (
                f"Clinic data snapshot: {json.dumps(data)}\n"
                f"Active outbound patient (if any): {active_patient or 'None'}\n"
                f"Conversation history: {json.dumps(history)}\n"
                f"Caller just said: {user_message}\n"
                f"Tools already executed THIS turn: {json.dumps(step_observations)}\n"
                "Decide the next tool call, OR set tool_name='none' to give your final reply_text."
            )

            decision = _call_gemini(context)
            reply_text = decision.reply_text
            call_ended = call_ended or decision.call_ended

            tool_name = decision.tool_name.strip().lower()
            if tool_name in ("", "none"):
                break

            result = run_tool(decision)
            trace_entry = {
                "tool": decision.tool_name,
                "thought": decision.thought,
                "args": {
                    k: v for k, v in {
                        "patient_name": decision.patient_name,
                        "appointment_id": decision.appointment_id,
                        "new_slot": decision.new_slot,
                        "outcome": decision.outcome,
                        "notes": decision.notes,
                    }.items() if v
                },
                "result": result,
            }
            tool_trace.append(trace_entry)
            step_observations.append(trace_entry)

            if tool_name == "log_call_outcome" and result.get("ok") and call_ended:
                break

        return {
            "reply_text": reply_text,
            "tool_trace": tool_trace,
            "call_ended": call_ended,
            "data": load_data(),
        }
    except Exception as e:
        print("GEMINI CALLING AGENT ERROR:", repr(e))
        return {
            "reply_text": f"API error: {type(e).__name__}. Check the VS Code terminal for details.",
            "tool_trace": [{"tool": "error", "thought": repr(e), "args": {}, "result": {"ok": False}}],
            "call_ended": False,
            "data": load_data(),
        }