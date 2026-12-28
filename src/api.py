"""REST API around the agent."""
import logging
import os
import sqlite3
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent  # noqa: E402

log = logging.getLogger("api")
DB = os.environ.get("TRACK_DB", "db/pred.sqlite")
app = FastAPI(title="Video Search Agent")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/videos")
def videos():
    con = sqlite3.connect(DB)
    rows = con.execute("select name, fps, n_frames from videos order by name").fetchall()
    return [{"name": n, "fps": f, "seconds": round(float(k) / float(f), 1),
             "zones": list(agent.tools.ZONES.get(n, {}))} for n, f, k in rows]


@app.post("/ask")
def ask(body: Question):
    if not os.environ.get("GROQ_API_KEY"):
        raise HTTPException(500, "GROQ_API_KEY is not set on the server")
    try:
        return agent.ask(body.question, db=DB)
    except Exception:
        log.exception("agent call failed")
        raise HTTPException(502, "the language model call failed")