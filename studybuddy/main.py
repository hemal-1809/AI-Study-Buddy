import json
import os
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "study.db"
STATIC_INDEX = BASE_DIR / "static" / "index.html"

load_dotenv(BASE_DIR / ".env", override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"

MAX_INPUT_CHARS = 2000
MIN_INPUT_CHARS = 2
RATE_LIMIT_MAX = 8
RATE_LIMIT_WINDOW = 60.0

app = FastAPI(title="AI Study Buddy")

# In-memory rate limit store: ip -> list of request timestamps
_rate_limit_hits: dict[str, list[float]] = defaultdict(list)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device TEXT NOT NULL,
                topic TEXT NOT NULL,
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                created REAL NOT NULL
            )
            """
        )
        conn.commit()


init_db()


class ExplainRequest(BaseModel):
    topic: str


class ScoreRequest(BaseModel):
    device: str
    topic: str
    score: int
    total: int


def _check_rate_limit(client_ip: str) -> None:
    now = time.time()
    cutoff = now - RATE_LIMIT_WINDOW
    hits = [ts for ts in _rate_limit_hits[client_ip] if ts > cutoff]
    if len(hits) >= RATE_LIMIT_MAX:
        _rate_limit_hits[client_ip] = hits
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute before trying again.",
        )
    hits.append(now)
    _rate_limit_hits[client_ip] = hits


async def call_ai(prompt: str) -> dict:
    """Single entry point for all Gemini API calls."""
    if not GEMINI_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Server is missing GEMINI_API_KEY configuration.",
        )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.4,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": GEMINI_API_KEY,
    }

    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException:
        elapsed = time.perf_counter() - start
        print(f"[AI] Timeout after {elapsed:.2f}s")
        raise HTTPException(status_code=502, detail="AI is busy, please try again.")
    except httpx.RequestError as exc:
        elapsed = time.perf_counter() - start
        print(f"[AI] Request error after {elapsed:.2f}s: {exc}")
        raise HTTPException(status_code=502, detail="AI is busy, please try again.")

    elapsed = time.perf_counter() - start
    print(f"[AI] {GEMINI_MODEL} responded with HTTP {resp.status_code} in {elapsed:.2f}s")

    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail="AI is busy, please try again.")

    try:
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        parsed = json.loads(text)
    except (ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(
            status_code=502,
            detail="AI returned an unexpected response. Please try again.",
        )

    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=502,
            detail="AI returned an unexpected response. Please try again.",
        )

    return parsed


def _build_tutor_prompt(topic: str) -> str:
    return (
        "You are a friendly, patient study tutor for students.\n"
        "Accept ONLY genuine study topics, educational questions, or study notes.\n"
        "If the input is off-topic (not related to learning/studying), nonsensical, or harmful, "
        'return ONLY this exact JSON: {"error": "Please enter a study topic."}\n\n'
        "Otherwise, return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "explanation": "Simple, clear explanation in under 150 words.",\n'
        '  "examples": ["Example 1...", "Example 2..."],\n'
        '  "quiz": [\n'
        '    {"q": "Question text?", "options": ["Option A", "Option B", "Option C", "Option D"], "answer_index": 0}\n'
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- explanation: max 150 words, simple words.\n"
        "- examples: exactly 2 short, helpful examples.\n"
        "- quiz: exactly 4 multiple-choice questions.\n"
        "- Each question must have exactly 4 options and an integer answer_index from 0 to 3.\n\n"
        f"Student input:\n{topic}"
    )


def _validate_ai_result(result: dict) -> dict:
    if "error" in result:
        raise HTTPException(
            status_code=400,
            detail=str(result.get("error") or "Please enter a study topic."),
        )

    explanation = result.get("explanation")
    examples = result.get("examples")
    quiz = result.get("quiz")

    if (
        not isinstance(explanation, str)
        or not explanation.strip()
        or not isinstance(examples, list)
        or len(examples) != 2
        or not all(isinstance(ex, str) and ex.strip() for ex in examples)
        or not isinstance(quiz, list)
        or len(quiz) != 4
    ):
        raise HTTPException(
            status_code=502,
            detail="AI returned an incomplete response. Please try again.",
        )

    cleaned_quiz = []
    for item in quiz:
        if not isinstance(item, dict):
            raise HTTPException(
                status_code=502,
                detail="AI returned an invalid quiz format. Please try again.",
            )
        q = item.get("q")
        options = item.get("options")
        answer_index = item.get("answer_index")
        if (
            not isinstance(q, str)
            or not q.strip()
            or not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(opt, str) and opt.strip() for opt in options)
            or not isinstance(answer_index, int)
            or isinstance(answer_index, bool)
            or answer_index < 0
            or answer_index > 3
        ):
            raise HTTPException(
                status_code=502,
                detail="AI returned an invalid quiz format. Please try again.",
            )
        cleaned_quiz.append(
            {
                "q": q.strip(),
                "options": [opt.strip() for opt in options],
                "answer_index": answer_index,
            }
        )

    return {
        "explanation": explanation.strip(),
        "examples": [ex.strip() for ex in examples],
        "quiz": cleaned_quiz,
    }


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.post("/api/explain")
async def explain_topic(body: ExplainRequest, request: Request) -> dict:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    _check_rate_limit(client_ip)

    topic = body.topic.strip()
    if len(topic) < MIN_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail="Please enter at least 2 characters.",
        )
    if len(topic) > MAX_INPUT_CHARS:
        topic = topic[:MAX_INPUT_CHARS]

    prompt = _build_tutor_prompt(topic)
    raw_result = await call_ai(prompt)
    return _validate_ai_result(raw_result)


@app.post("/api/score")
async def save_score(body: ScoreRequest) -> dict:
    device = body.device.strip()[:100]
    topic = body.topic.strip()[:MAX_INPUT_CHARS]
    if not device or not topic:
        raise HTTPException(status_code=400, detail="Device and topic are required.")
    if body.total <= 0 or body.score < 0 or body.score > body.total:
        raise HTTPException(status_code=400, detail="Invalid score values.")

    created = time.time()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO history (device, topic, score, total, created) VALUES (?, ?, ?, ?, ?)",
            (device, topic, body.score, body.total, created),
        )
        conn.commit()

    return {"status": "ok", "created": created}


@app.get("/api/history/{device}")
async def get_history(device: str) -> dict:
    clean_device = device.strip()[:100]
    if not clean_device:
        return {"items": []}

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, topic, score, total, created
            FROM history
            WHERE device = ?
            ORDER BY created DESC, id DESC
            LIMIT 20
            """,
            (clean_device,),
        ).fetchall()

    items = [
        {
            "id": row["id"],
            "topic": row["topic"],
            "score": row["score"],
            "total": row["total"],
            "created": row["created"],
        }
        for row in rows
    ]
    return {"items": items}
