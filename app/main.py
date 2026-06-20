"""
app/main.py
FastAPI server -- REST API + frontend.

Endpoints:
  GET  /           -> Chat UI
  GET  /api/status -> Vector store stats
  GET  /api/acts   -> List of indexed Acts
  POST /api/ask    -> { question, use_rerank? } -> { answer, sources }
  POST /api/ingest -> Re-run ingestion pipeline

Run:
    uvicorn app.main:app --reload --port 8000
"""
import os, sys, subprocess
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.rag import answer_question, get_status, get_act_list

app = FastAPI(title="SG Laws RAG API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), "templates")
STATIC_DIR   = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class AskRequest(BaseModel):
    question:   str
    use_rerank: bool = True


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(os.path.join(TEMPLATE_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/status")
async def status():
    return get_status()


@app.get("/api/acts")
async def acts():
    return {"acts": get_act_list()}


@app.post("/api/ask")
async def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    st = get_status()
    if not st["ready"]:
        raise HTTPException(status_code=503, detail="Vector store not ready. Run python app/ingest.py first.")
    try:
        return answer_question(req.question, use_rerank=req.use_rerank)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest")
async def ingest():
    script = os.path.join(os.path.dirname(__file__), "ingest.py")
    try:
        result = subprocess.run(
            [sys.executable, script], capture_output=True, text=True, timeout=600
        )
        if result.returncode == 0:
            return {"success": True, "log": result.stdout}
        raise HTTPException(status_code=500, detail=result.stderr)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="Ingestion timed out (>600s)")
