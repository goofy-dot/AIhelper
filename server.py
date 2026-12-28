import os
import json
from typing import List, Optional, Dict, Any
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import psycopg2
from psycopg2.extras import RealDictCursor

# Load database URL from environment variable for security.
# Example: export DATABASE_URL="postgresql://user:password@host:5432/postgres"
DATABASE_URL = os.getenv("DATABASE_URL")

app = FastAPI(title="BranchLearn Database API", version="1.0.0")

# Allow frontend requests during local development / preview
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db_connection():
    """Creates and returns a PostgreSQL connection using DATABASE_URL."""
    if not DATABASE_URL:
        raise HTTPException(
            status_code=500,
            detail="DATABASE_URL environment variable is not set.",
        )
    try:
        return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {exc}")


def init_db():
    """Initializes the BranchLearn tables if they do not exist."""
    if not DATABASE_URL:
        return
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS learning_sessions (
                    id SERIAL PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    level TEXT NOT NULL,
                    confidence TEXT,
                    score_pct INTEGER DEFAULT 0,
                    evaluation JSONB,
                    nodes JSONB,
                    pretest_answers JSONB,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS tutor_messages (
                    id SERIAL PRIMARY KEY,
                    session_id INTEGER REFERENCES learning_sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.commit()
    finally:
        conn.close()


@app.on_event("startup")
def on_startup():
    try:
        init_db()
    except Exception as e:
        print(f"[BranchLearn DB] Startup warning: {e}")


class SessionPayload(BaseModel):
    user_id: str
    topic: str
    level: str
    confidence: Optional[str] = ""
    score_pct: int = 0
    evaluation: Optional[Dict[str, Any]] = None
    nodes: Optional[List[Dict[str, Any]]] = None
    pretest_answers: Optional[List[Dict[str, Any]]] = None


class TutorMessagePayload(BaseModel):
    session_id: int
    role: str
    content: str


@app.get("/")
def serve_frontend():
    """Serves the BranchLearn HTML frontend at the root URL."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "branch_learn.html"),
        os.path.join(os.getcwd(), "branch_learn.html"),
    ]
    for html_path in candidates:
        if os.path.exists(html_path):
            return FileResponse(html_path)
    return {"status": "ok", "message": "Backend is running. Add branch_learn.html next to server.py to serve it here."}


@app.get("/api/health")
def health_check():
    """Simple health check endpoint."""
    db_url = os.getenv("DATABASE_URL", "").strip()
    return {
        "status": "ok",
        "database_configured": bool(db_url),
        "has_db_key": "DATABASE_URL" in os.environ,
    }


@app.post("/api/sessions")
def create_session(payload: SessionPayload):
    """Creates and persists a new learning session."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO learning_sessions
                    (user_id, topic, level, confidence, score_pct, evaluation, nodes, pretest_answers, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id, user_id, topic, level, score_pct, updated_at;
                """,
                (
                    payload.user_id,
                    payload.topic,
                    payload.level,
                    payload.confidence,
                    payload.score_pct,
                    json.dumps(payload.evaluation) if payload.evaluation else None,
                    json.dumps(payload.nodes) if payload.nodes else None,
                    json.dumps(payload.pretest_answers) if payload.pretest_answers else None,
                    datetime.utcnow(),
                ),
            )
            row = cur.fetchone()
            conn.commit()
            return {"session": row}
    finally:
        conn.close()


@app.get("/api/sessions/{user_id}")
def list_sessions(user_id: str):
    """Returns all saved learning sessions for a given user."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, user_id, topic, level, confidence, score_pct, evaluation, nodes, pretest_answers, updated_at
                FROM learning_sessions
                WHERE user_id = %s
                ORDER BY updated_at DESC;
                """,
                (user_id,),
            )
            rows = cur.fetchall()
            return {"sessions": rows}
    finally:
        conn.close()


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: int):
    """Deletes a saved learning session and its tutor chat history."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM learning_sessions WHERE id = %s RETURNING id;", (session_id,))
            deleted = cur.fetchone()
            if not deleted:
                raise HTTPException(status_code=404, detail="Session not found")
            conn.commit()
            return {"deleted_id": deleted["id"]}
    finally:
        conn.close()


@app.post("/api/messages")
def save_message(payload: TutorMessagePayload):
    """Saves a tutor chat message tied to a learning session."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO tutor_messages (session_id, role, content)
                VALUES (%s, %s, %s)
                RETURNING id, session_id, role, content, created_at;
                """,
                (payload.session_id, payload.role, payload.content),
            )
            row = cur.fetchone()
            conn.commit()
            return {"message": row}
    finally:
        conn.close()


@app.get("/api/messages/{session_id}")
def get_messages(session_id: int):
    """Fetches tutor chat history for a learning session."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, session_id, role, content, created_at
                FROM tutor_messages
                WHERE session_id = %s
                ORDER BY created_at ASC;
                """,
                (session_id,),
            )
            return {"messages": cur.fetchall()}
    finally:
        conn.close()
