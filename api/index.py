"""FastAPI backend for Feynman — Teach-Back Study Studio (local + Vercel Serverless)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from .gemini_coach import (
        build_concept_map,
        evaluate_teach_back,
        generate_recall_drill,
        resolve_api_key,
        resolve_model_name,
    )
    from .rag import Chunk, chunk_study_notes, extract_text_from_upload, make_bigrams, tokenize
    from .samples import SAMPLE_PACKS
except ImportError:
    from gemini_coach import (
        build_concept_map,
        evaluate_teach_back,
        generate_recall_drill,
        resolve_api_key,
        resolve_model_name,
    )
    from rag import Chunk, chunk_study_notes, extract_text_from_upload, make_bigrams, tokenize
    from samples import SAMPLE_PACKS

BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(title="Feynman — Teach-Back Study Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class IngestRequest(BaseModel):
    title: str = Field(default="My Study Notes", max_length=120)
    notes: str = Field(..., min_length=20, max_length=60000)


class TeachRequest(BaseModel):
    explanation: str = Field(..., min_length=4, max_length=8000)
    notes: str = Field(..., min_length=20, max_length=60000)
    concepts: list[dict[str, Any]] = Field(default_factory=list)
    history: list[dict[str, str]] = Field(default_factory=list)


class DrillRequest(BaseModel):
    notes: str = Field(..., min_length=20, max_length=60000)
    concepts: list[dict[str, Any]] = Field(default_factory=list)


def _rebuild_chunks(notes: str) -> list[Chunk]:
    chunks = chunk_study_notes(notes)
    if not chunks:
        toks = tokenize(notes)
        chunks = [
            Chunk(
                id="S1",
                section="Study Notes",
                text=notes[:600],
                tokens=toks,
                bigrams=make_bigrams(toks),
            )
        ]
    return chunks


@app.get("/api/health")
async def health(x_gemini_key: str | None = Header(default=None)):
    key = resolve_api_key(x_gemini_key)
    return {
        "status": "ok",
        "gemini_configured": bool(key),
        "model": resolve_model_name(),
        "mode": "gemini_live" if key else "guided_demo",
    }


@app.get("/api/samples")
async def list_samples(x_gemini_key: str | None = Header(default=None)):
    key = resolve_api_key(x_gemini_key)
    enriched = []
    for pack in SAMPLE_PACKS:
        chunks = _rebuild_chunks(pack["notes"])
        # Use fast deterministic concept map for sample listing to keep initial load snappy
        concepts, _, _ = await build_concept_map(chunks, pack["title"], api_key=None)
        enriched.append(
            {
                **pack,
                "chunks": [c.to_dict() for c in chunks],
                "concepts": concepts,
            }
        )
    return {
        "samples": enriched,
        "gemini_configured": bool(key),
        "mode": "gemini_live" if key else "guided_demo",
    }


@app.post("/api/ingest")
async def ingest_notes(
    req: IngestRequest,
    x_gemini_key: str | None = Header(default=None),
):
    key = resolve_api_key(x_gemini_key)
    chunks = _rebuild_chunks(req.notes)
    concepts, mode, warning = await build_concept_map(chunks, req.title, api_key=key)
    return {
        "title": req.title.strip() or "My Study Notes",
        "chunks": [c.to_dict() for c in chunks],
        "concepts": concepts,
        "mode": mode,
        "warning": warning,
    }


@app.post("/api/upload")
async def upload_notes(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    x_gemini_key: str | None = Header(default=None),
):
    raw = await file.read()
    if len(raw) > 2 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 2 MB).")
    try:
        text = extract_text_from_upload(file.filename or "notes.txt", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="Uploaded file did not contain enough readable text.")

    key = resolve_api_key(x_gemini_key)
    resolved_title = title.strip() or (file.filename or "Uploaded Notes").rsplit(".", 1)[0]
    chunks = _rebuild_chunks(text[:60000])
    concepts, mode, warning = await build_concept_map(chunks, resolved_title, api_key=key)
    return {
        "title": resolved_title,
        "notes": text[:60000],
        "chunks": [c.to_dict() for c in chunks],
        "concepts": concepts,
        "mode": mode,
        "warning": warning,
    }


@app.post("/api/teach")
async def teach_back(
    req: TeachRequest,
    x_gemini_key: str | None = Header(default=None),
):
    key = resolve_api_key(x_gemini_key)
    chunks = _rebuild_chunks(req.notes)
    concepts = req.concepts
    if not concepts:
        concepts, _, _ = await build_concept_map(chunks, "Study Notes", api_key=None)
    result = await evaluate_teach_back(
        explanation=req.explanation.strip(),
        chunks=chunks,
        concepts=concepts,
        history=req.history,
        api_key=key,
    )
    return result


@app.post("/api/drill")
async def recall_drill(
    req: DrillRequest,
    x_gemini_key: str | None = Header(default=None),
):
    key = resolve_api_key(x_gemini_key)
    chunks = _rebuild_chunks(req.notes)
    concepts = req.concepts
    if not concepts:
        concepts, _, _ = await build_concept_map(chunks, "Study Notes", api_key=None)
    return await generate_recall_drill(chunks=chunks, concepts=concepts, api_key=key)


# Serve static frontend locally (on Vercel, public/ is served automatically by the CDN)
if not os.getenv("VERCEL") and PUBLIC_DIR.exists():
    @app.get("/")
    async def serve_index():
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
