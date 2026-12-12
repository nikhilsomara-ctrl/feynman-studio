"""Automated tests for RAG retrieval, coaching endpoints, and static serving."""

from fastapi.testclient import TestClient

from api.index import app
from api.rag import chunk_study_notes, retrieve_relevant_chunks

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] in {"gemini_live", "guided_demo"}


def test_samples_endpoint_returns_enriched_packs():
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    samples = resp.json()["samples"]
    assert len(samples) >= 3
    first = samples[0]
    assert len(first["chunks"]) >= 3
    assert len(first["concepts"]) >= 3
    assert first["starter_attempt"]


def test_rag_chunking_and_retrieval_prefers_majority_section():
    samples = client.get("/api/samples").json()["samples"]
    raft = next(s for s in samples if s["id"] == "raft-consensus")
    chunks = chunk_study_notes(raft["notes"])
    hits = retrieve_relevant_chunks(
        "The leader waits for every single follower to acknowledge before committing.",
        chunks,
        top_k=3,
    )
    assert len(hits) >= 2
    sections = [h["section"].lower() for h in hits]
    assert any("majority" in sec or "replication" in sec for sec in sections)


def test_teach_endpoint_catches_raft_misconception_in_guided_mode():
    samples = client.get("/api/samples").json()["samples"]
    raft = next(s for s in samples if s["id"] == "raft-consensus")
    resp = client.post(
        "/api/teach",
        json={
            "explanation": raft["starter_attempt"],
            "notes": raft["notes"],
            "concepts": raft["concepts"],
            "history": [],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["gentle_correction"] is not None
    assert "majority" in data["gentle_correction"].lower()
    assert len(data["retrieved_sources"]) >= 2
    assert len(data["concept_updates"]) == len(raft["concepts"])


def test_ingest_custom_notes_and_drill():
    notes = """# Caching Basics

## 1. Cache Hit vs Miss
When requested data exists in fast memory, it is a cache hit. Otherwise the app fetches from the slower database (cache miss).

## 2. Eviction Policies
LRU (Least Recently Used) evicts items that have not been accessed recently when cache capacity is full.
"""
    ingest_resp = client.post("/api/ingest", json={"title": "Caching", "notes": notes})
    assert ingest_resp.status_code == 200
    ingested = ingest_resp.json()
    assert len(ingested["chunks"]) >= 2
    assert len(ingested["concepts"]) == 2

    drill_resp = client.post(
        "/api/drill",
        json={"notes": notes, "concepts": ingested["concepts"]},
    )
    assert drill_resp.status_code == 200
    drill = drill_resp.json()
    assert drill["question"]
    assert drill["source_id"].startswith("S")


def test_index_html_served():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Feynman" in resp.text
