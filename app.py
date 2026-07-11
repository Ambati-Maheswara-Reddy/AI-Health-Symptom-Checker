"""
AI Health Symptom Checker — Flask Backend
Powered by IBM Watsonx.ai Granite

Requires Python 3.11+ and ibm-watsonx-ai>=1.5.0
"""

import os
import re
import json
import logging
from threading import Lock
from typing import Optional

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from dotenv import load_dotenv

# ── IBM Watsonx.ai SDK (>=1.5.0) ───────────────────────────────────────────────
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# ── Bootstrap ──────────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-in-prod")
CORS(app)

# ── Credentials (read once at startup after load_dotenv) ───────────────────────
IBM_API_KEY     = os.getenv("IBM_API_KEY", "").strip()
IBM_PROJECT_ID  = os.getenv("IBM_PROJECT_ID", "").strip()
IBM_WATSONX_URL = os.getenv("IBM_WATSONX_URL", "https://us-south.ml.cloud.ibm.com").strip()

# ── Model configuration ────────────────────────────────────────────────────────
# Prefer Granite 4 small; fall back to the proven Granite 3 8B instruct model.
# See: https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-models.html
GRANITE_MODEL_ID = os.getenv("GRANITE_MODEL_ID", "ibm/granite-4-h-small")
GRANITE_FALLBACK_ID = "ibm/granite-3-8b-instruct"

# Generation parameters — low temperature for consistent, deterministic medical guidance.
GENERATION_PARAMS = {
    GenParams.MAX_NEW_TOKENS:      1024,
    GenParams.MIN_NEW_TOKENS:      80,
    GenParams.TEMPERATURE:         0.2,   # close to deterministic for medical responses
    GenParams.TOP_P:               0.85,
    GenParams.REPETITION_PENALTY:  1.1,
}

# ── Lazy singleton — one ModelInference per process, thread-safe ───────────────
_model_instance: Optional[ModelInference] = None
_model_lock = Lock()


def _create_model(model_id: str) -> ModelInference:
    """Create a ModelInference instance for the given model_id."""
    credentials = Credentials(url=IBM_WATSONX_URL, api_key=IBM_API_KEY)
    return ModelInference(
        model_id=model_id,
        credentials=credentials,
        project_id=IBM_PROJECT_ID,
        params=GENERATION_PARAMS,
        validate=False,
    )


def get_model() -> ModelInference:
    """
    Return a cached ModelInference instance.
    Tries GRANITE_MODEL_ID first; falls back to GRANITE_FALLBACK_ID if
    the primary model is unavailable (404 / model-not-found errors).
    Thread-safe via a module-level lock.
    """
    global _model_instance
    if _model_instance is not None:
        return _model_instance

    with _model_lock:
        if _model_instance is not None:
            return _model_instance

        for model_id in (GRANITE_MODEL_ID, GRANITE_FALLBACK_ID):
            try:
                logger.info("Initialising Watsonx.ai ModelInference (model=%s, url=%s)",
                            model_id, IBM_WATSONX_URL)
                _model_instance = _create_model(model_id)
                logger.info("Watsonx.ai ModelInference ready (model=%s).", model_id)
                return _model_instance
            except Exception as exc:
                err_str = str(exc).lower()
                # Only fall back for model-not-found type errors
                if any(kw in err_str for kw in ("not found", "404", "model_id", "unsupported")):
                    logger.warning("Model %s not available, trying fallback. Reason: %s",
                                   model_id, exc)
                    continue
                raise  # Re-raise auth / network errors immediately

        raise RuntimeError(
            f"Neither {GRANITE_MODEL_ID} nor {GRANITE_FALLBACK_ID} could be initialised."
        )


# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable AI health assistant helping users understand their symptoms.

Your job for EVERY request:
1. Analyze the patient's reported symptoms carefully.
2. List the most likely possible health conditions (educational purposes only).
3. Rate severity as exactly one of: Low, Medium, or High.
4. Give concise, practical home-care tips.
5. Give preventive advice to reduce recurrence.
6. State specific signs that mean the patient should see a doctor.
7. Flag any life-threatening emergency symptoms.

IMPORTANT: You MUST respond with ONLY a single valid JSON object — no preamble, no explanation outside the JSON.

Required JSON schema (all keys mandatory):
{
  "disclaimer": "<one-sentence educational disclaimer>",
  "possible_conditions": ["<condition>", "<condition>", "<condition>"],
  "severity": "<Low|Medium|High>",
  "severity_reason": "<1-2 sentence explanation>",
  "home_care_tips": ["<tip>", "<tip>", "<tip>"],
  "preventive_advice": ["<advice>", "<advice>"],
  "when_to_see_doctor": ["<sign>", "<sign>"],
  "is_emergency": <true|false>,
  "emergency_message": "<urgent guidance if is_emergency=true, else empty string>",
  "summary": "<2-3 sentence plain-English assessment of the symptoms>"
}"""


def build_prompt(symptoms: str, chat_history: list) -> str:
    """Build the full instruction prompt with optional conversation history (last 4 turns)."""
    history_block = ""
    for turn in chat_history[-4:]:
        role    = turn.get("role", "user")
        content = turn.get("content", "").strip()
        if not content:
            continue
        prefix = "Patient" if role == "user" else "Assistant"
        history_block += f"{prefix}: {content}\n"

    prompt = SYSTEM_PROMPT + "\n\n"
    if history_block:
        prompt += f"Previous conversation:\n{history_block}\n"
    prompt += f"Patient reports: {symptoms}\n\nJSON response:"
    return prompt


# ── Emergency keyword pre-scan ─────────────────────────────────────────────────
EMERGENCY_KEYWORDS = [
    "chest pain", "chest tightness",
    "can't breathe", "cannot breathe", "difficulty breathing", "stopped breathing",
    "stroke", "heart attack", "cardiac arrest",
    "unconscious", "unresponsive", "passed out",
    "severe bleeding", "bleeding heavily", "coughing blood", "vomiting blood",
    "seizure", "convulsion",
    "overdose", "poisoning", "swallowed poison",
    "severe allergic", "anaphylaxis", "throat swelling",
    "paralysis", "can't move", "cannot move",
    "sudden blindness", "sudden vision loss",
    "sudden numbness", "face drooping",
    "slurred speech", "can't speak", "cannot speak",
    "severe head injury", "head trauma",
    "suicidal", "suicide",
]

EMERGENCY_RESPONSE_MESSAGE = (
    "⚠️ EMERGENCY — Your symptoms may indicate a life-threatening condition. "
    "CALL EMERGENCY SERVICES IMMEDIATELY (911 in the US / 112 in Europe / 999 in the UK). "
    "Do not drive yourself. Go to the nearest emergency room without delay."
)


def pre_check_emergency(text: str) -> bool:
    """Quick keyword scan executed before the LLM call to catch obvious emergencies fast."""
    lowered = text.lower()
    return any(kw in lowered for kw in EMERGENCY_KEYWORDS)


# ── Response parser ────────────────────────────────────────────────────────────
_REQUIRED_KEYS = {
    "disclaimer", "possible_conditions", "severity", "severity_reason",
    "home_care_tips", "preventive_advice", "when_to_see_doctor",
    "is_emergency", "emergency_message", "summary",
}

_FALLBACK_LISTS: dict = {
    "possible_conditions": [],
    "home_care_tips":      [],
    "preventive_advice":   [],
    "when_to_see_doctor":  [],
}


def _extract_json_str(raw: str) -> str:
    """
    Extract the first complete JSON object from raw model output.

    Handles:
    - Markdown code fences: ```json ... ``` or ``` ... ```
    - Preamble / postamble text around the JSON
    - Nested braces inside the JSON (brace-balanced extraction)
    """
    # Strip markdown code fences first
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fenced:
        return fenced.group(1)

    # Brace-balanced extraction starting at the first '{'
    start = raw.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model response. Raw: {raw[:500]!r}")

    depth = 0
    in_str = False
    escape = False
    for i, ch in enumerate(raw[start:], start):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]

    raise ValueError(f"Unbalanced JSON braces in model response. Raw: {raw[:500]!r}")


def parse_model_response(raw: str) -> dict:
    """
    Extract and validate the JSON payload from the model's raw response text.

    Strategy:
      1. Strip markdown fences / preamble; extract brace-balanced JSON string.
      2. Parse as JSON.
      3. Fill in any missing keys with safe defaults so the frontend never breaks.
    """
    json_str = _extract_json_str(raw)
    data = json.loads(json_str)

    # Ensure every required key is present
    data.setdefault("disclaimer",       "This analysis is for educational purposes only and is not medical advice.")
    data.setdefault("possible_conditions", [])
    data.setdefault("severity",         "Medium")
    data.setdefault("severity_reason",  "")
    data.setdefault("home_care_tips",   [])
    data.setdefault("preventive_advice",[])
    data.setdefault("when_to_see_doctor",[])
    data.setdefault("is_emergency",     False)
    data.setdefault("emergency_message","")
    data.setdefault("summary",          "")

    # Coerce list fields — model sometimes returns a string instead of list
    for key in _FALLBACK_LISTS:
        if not isinstance(data.get(key), list):
            val = data.get(key)
            data[key] = [str(val)] if val else []

    # Normalize severity capitalisation
    sev = str(data.get("severity", "Medium")).strip().capitalize()
    if sev not in ("Low", "Medium", "High"):
        sev = "Medium"
    data["severity"] = sev

    # Coerce is_emergency to bool
    data["is_emergency"] = bool(data.get("is_emergency", False))

    return data


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    POST /api/analyze
    Body : { "symptoms": "<string>", "chat_history": [{"role":"user","content":"..."},...] }
    Returns a structured JSON analysis from IBM Granite.
    """
    # Validate credentials presence
    if not IBM_API_KEY or not IBM_PROJECT_ID:
        logger.warning("Analyze called but IBM credentials are not configured.")
        return jsonify({
            "error": (
                "IBM Watsonx.ai credentials are not configured. "
                "Please copy .env.example to .env and fill in IBM_API_KEY and IBM_PROJECT_ID."
            )
        }), 503

    body         = request.get_json(silent=True) or {}
    symptoms     = (body.get("symptoms") or "").strip()
    chat_history = body.get("chat_history") or []

    # Input validation
    if not symptoms:
        return jsonify({"error": "Please describe your symptoms."}), 400
    if len(symptoms) > 2000:
        return jsonify({"error": "Input too long — please limit to 2000 characters."}), 400
    if not isinstance(chat_history, list):
        chat_history = []

    # Fast-path emergency keyword scan (runs before LLM call)
    keyword_emergency = pre_check_emergency(symptoms)

    # Call Watsonx.ai
    try:
        model  = get_model()
        prompt = build_prompt(symptoms, chat_history)

        logger.info("Requesting generation — model=%s, prompt_chars=%d",
                    GRANITE_MODEL_ID, len(prompt))

        raw_response = model.generate_text(prompt=prompt)

        logger.info("Generation complete — response_chars=%d, preview=%r",
                    len(raw_response), raw_response[:200])

        result = parse_model_response(raw_response)

    except (json.JSONDecodeError, ValueError) as exc:
        logger.error("JSON parse error: %s | raw preview: %r", exc, raw_response[:300] if 'raw_response' in dir() else "")
        return jsonify({
            "error": "The AI returned an unexpected response format. Please try again."
        }), 502
    except Exception as exc:
        logger.exception("Watsonx.ai generation failed")
        # Reset the cached model so the next request tries a fresh connection
        global _model_instance
        _model_instance = None
        # Return a clean user-facing message (not the raw SDK exception)
        err_lower = str(exc).lower()
        if "credentials" in err_lower or "api key" in err_lower or "401" in err_lower or "bxnim" in err_lower:
            msg = "Authentication failed. Please check your IBM_API_KEY in the .env file."
        elif "project" in err_lower or "guid" in err_lower or "wscpa" in err_lower:
            msg = "Invalid project ID. Please check your IBM_PROJECT_ID in the .env file."
        elif "not found" in err_lower or "404" in err_lower:
            msg = "The AI model could not be found. Please check model availability in your Watsonx.ai region."
        elif "timeout" in err_lower or "timed out" in err_lower:
            msg = "The request timed out. Please try again."
        else:
            msg = "The AI service is temporarily unavailable. Please try again in a moment."
        return jsonify({"error": msg}), 502

    # Ensure emergency flag is set if keyword scan fired
    if keyword_emergency:
        result["is_emergency"] = True
        if not result.get("emergency_message"):
            result["emergency_message"] = EMERGENCY_RESPONSE_MESSAGE

    return jsonify(result), 200


@app.route("/api/health", methods=["GET"])
def health_check():
    """Liveness probe — confirms server is up and credentials are configured."""
    return jsonify({
        "status":              "ok",
        "model":               GRANITE_MODEL_ID,
        "fallback_model":      GRANITE_FALLBACK_ID,
        "watsonx_url":         IBM_WATSONX_URL,
        "credentials_present": bool(IBM_API_KEY and IBM_PROJECT_ID),
    }), 200


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")
    port       = int(os.getenv("PORT", 5000))
    logger.info("Starting Health Symptom Checker on http://0.0.0.0:%d (debug=%s)", port, debug_mode)
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
