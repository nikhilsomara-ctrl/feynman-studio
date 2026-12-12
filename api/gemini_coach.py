"""Google Gemini API integration + grounded RAG coaching & fallback evaluation."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

try:
    from .rag import Chunk, extract_concepts_fallback, retrieve_relevant_chunks, tokenize
except ImportError:
    from rag import Chunk, extract_concepts_fallback, retrieve_relevant_chunks, tokenize

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def resolve_api_key(header_key: str | None) -> str | None:
    """Prefer user-supplied session key if provided, else server GEMINI_API_KEY."""
    if header_key and header_key.strip():
        return header_key.strip()
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    return env_key or None


def resolve_model_name() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


async def call_gemini_json(
    api_key: str,
    system_instruction: str,
    user_prompt: str,
    temperature: float = 0.35,
) -> dict[str, Any]:
    """Call Gemini REST API requesting structured JSON output."""
    models_to_try = [resolve_model_name()]
    if models_to_try[0] != "gemini-2.0-flash":
        models_to_try.append("gemini-2.0-flash")

    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }

    last_error = "Gemini request failed"
    async with httpx.AsyncClient(timeout=28.0) as client:
        for model in models_to_try:
            url = GEMINI_ENDPOINT.format(model=model)
            resp = await client.post(
                url,
                params={"key": api_key},
                json=payload,
            )
            if resp.status_code == 404:
                last_error = f"Model {model} unavailable (404)"
                continue
            if resp.status_code >= 400:
                detail = resp.text[:300]
                try:
                    detail = resp.json().get("error", {}).get("message", detail)
                except Exception:
                    pass
                raise RuntimeError(f"Gemini API error ({resp.status_code}): {detail}")

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError("Gemini returned no candidates.")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts).strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response.")
            return json.loads(_strip_json_fences(text))

    raise RuntimeError(last_error)


async def build_concept_map(
    chunks: list[Chunk],
    title: str,
    api_key: str | None,
) -> tuple[list[dict], str, str | None]:
    """Extract 4-5 core concepts from chunks via Gemini, or fallback deterministically."""
    fallback = extract_concepts_fallback(chunks, max_concepts=5)
    if not api_key:
        return fallback, "guided_demo", None

    passages_block = "\n\n".join(
        f"[{c.id} | {c.section}]\n{c.text}" for c in chunks[:12]
    )
    system = (
        "You extract a concise learning concept map from study notes. "
        "Return strict JSON: {\"concepts\": [{\"id\": \"kebab-slug\", \"title\": \"Short Concept Title\", "
        "\"summary\": \"One clear sentence\", \"source_id\": \"S1\"}]}. "
        "Extract 4 to 5 distinct, testable core concepts."
    )
    prompt = f"Study topic: {title}\n\nNotes passages:\n{passages_block}"

    try:
        parsed = await call_gemini_json(api_key, system, prompt, temperature=0.2)
        raw_concepts = parsed.get("concepts") or []
        valid_ids = {c.id for c in chunks}
        concepts = []
        for idx, item in enumerate(raw_concepts[:6], start=1):
            c_title = str(item.get("title", f"Concept {idx}")).strip()[:60]
            slug = re.sub(r"[^a-z0-9]+", "-", str(item.get("id", c_title)).lower()).strip("-")
            src = str(item.get("source_id", chunks[0].id if chunks else "S1")).strip()
            if src not in valid_ids and chunks:
                src = chunks[min(idx - 1, len(chunks) - 1)].id
            concepts.append(
                {
                    "id": slug or f"concept-{idx}",
                    "title": c_title,
                    "summary": str(item.get("summary", "")).strip()[:160],
                    "source_id": src,
                    "status": "untouched",
                    "confidence": 0,
                    "note": "Not explained yet — teach this in your own words.",
                }
            )
        if concepts:
            return concepts, "gemini_live", None
    except Exception as exc:
        return fallback, "guided_demo", str(exc)

    return fallback, "guided_demo", None


def _guided_demo_evaluate(
    explanation: str,
    retrieved: list[dict],
    concepts: list[dict],
) -> dict[str, Any]:
    """Deterministic RAG-grounded evaluator when no Gemini API key is active."""
    exp_lower = explanation.lower()
    exp_tokens = set(tokenize(explanation))

    nailed: list[str] = []
    correction: str | None = None
    concept_updates: list[dict] = []

    # Spot realistic human misconceptions in sample packs or general phrasing
    if any(p in exp_lower for p in ["every single follower", "all followers", "every node", "all nodes"]):
        for r in retrieved:
            if "majority" in r["text"].lower():
                correction = (
                    f"Careful on quorum [{r['id']}]: Raft does NOT wait for every node — it commits and elects "
                    "once a strict majority (floor(N/2) + 1) acknowledges, so crashed minorities don't stall progress."
                )
                break

    if correction is None and "after softmax" in exp_lower:
        for r in retrieved:
            if "before" in r["text"].lower() and "softmax" in r["text"].lower():
                correction = (
                    f"Tiny order swap [{r['id']}]: causal masking sets future positions to -infinity BEFORE softmax, "
                    "not after, so exp(-inf) becomes 0 and the remaining weights still sum to 1."
                )
                break

    if correction is None and ("for memory" in exp_lower or "save memory" in exp_lower):
        for r in retrieved:
            if "gradient" in r["text"].lower():
                correction = (
                    f"Close, but different reason [{r['id']}]: dividing by sqrt(d_k) keeps dot-product variance near 1 "
                    "so softmax doesn't saturate and cause vanishing gradients — it's for training stability, not memory."
                )
                break

    # Score concept coverage against retrieved sources + explanation tokens
    best_next_concept = None
    for c in concepts:
        c_tokens = set(tokenize(f"{c['title']} {c['summary']}"))
        overlap = len(exp_tokens & c_tokens)
        has_misconception = (
            correction is not None
            and any(k in c["title"].lower() for k in ["majority", "quorum", "commit", "causal", "sqrt", "mask"])
        )
        prev_status = c.get("status", "untouched")
        prev_conf = int(c.get("confidence", 0))

        if has_misconception:
            status = "shaky"
            conf = max(prev_conf, 48)
            note = "Good intuition, subtle rule detail to tighten up."
        elif overlap >= 2:
            status = "solid"
            conf = max(prev_conf, 84)
            note = "Explained clearly in your own words."
            if len(nailed) < 2:
                nailed.append(f"You captured {c['title']} accurately [{c.get('source_id', 'S1')}].")
        elif overlap == 1 or prev_status == "shaky":
            status = "shaky"
            conf = max(prev_conf, 52)
            note = "Touched on this, needs one concrete detail."
            if best_next_concept is None:
                best_next_concept = c
        else:
            status = prev_status
            conf = prev_conf
            note = c.get("note", "Not covered yet.")
            if best_next_concept is None:
                best_next_concept = c

        concept_updates.append(
            {
                "id": c["id"],
                "status": status,
                "confidence": conf,
                "note": note,
            }
        )

    if not nailed and retrieved:
        top = retrieved[0]
        nailed.append(
            f"Nice start connecting your explanation to {top['section']} [{top['id']}]."
        )

    if best_next_concept is None and concepts:
        best_next_concept = concepts[-1]

    if correction:
        follow_up = (
            f"Knowing that, how would {best_next_concept['title'] if best_next_concept else 'the cluster'} "
            "behave if a network split cut off 2 out of 5 nodes?"
            if "majority" in correction.lower()
            else f"Makes sense! Want to try re-explaining {best_next_concept['title'] if best_next_concept else 'that piece'} in one crisp sentence?"
        )
        coach_reply = (
            "I really like how naturally you explained the core flow — you clearly get the big picture. "
            f"There's just one important nuance to sharpen from your notes: {correction}"
        )
    else:
        target_title = best_next_concept["title"] if best_next_concept else "the next piece"
        follow_up = f"How would you explain '{target_title}' to a friend without using textbook jargon?"
        coach_reply = (
            "That sounded super clear and grounded! You hit the main intuition without hiding behind buzzwords. "
            f"Let's push one step deeper on {target_title} to lock it in."
        )

    return {
        "coach_reply": coach_reply,
        "what_you_nailed": nailed[:2],
        "gentle_correction": correction,
        "follow_up_question": follow_up,
        "concept_updates": concept_updates,
        "mode": "guided_demo",
    }


async def evaluate_teach_back(
    explanation: str,
    chunks: list[Chunk],
    concepts: list[dict],
    history: list[dict],
    api_key: str | None,
) -> dict[str, Any]:
    """Retrieve relevant note chunks and coach the learner via Gemini (or Guided RAG fallback)."""
    retrieved = retrieve_relevant_chunks(explanation, chunks, top_k=4)

    if not api_key:
        result = _guided_demo_evaluate(explanation, retrieved, concepts)
        result["retrieved_sources"] = retrieved
        return result

    sources_block = "\n\n".join(
        f"[{r['id']} | Section: {r['section']} | Relevance: {r['score']}]\n{r['text']}"
        for r in retrieved
    )
    concepts_block = json.dumps(
        [{"id": c["id"], "title": c["title"], "status": c["status"]} for c in concepts],
        indent=2,
    )
    recent_turns = history[-6:] if history else []
    history_block = "\n".join(
        f"{t.get('role', 'user').upper()}: {t.get('text', '')}" for t in recent_turns
    )

    system_instruction = (
        "You are Maya, a warm, perceptive human study partner using the Feynman Technique. "
        "Your job is NOT to lecture or write long textbook paragraphs. Your job is to listen to the user's "
        "own-words explanation, compare it strictly against the retrieved source chunks [S1], [S2], etc., "
        "celebrate what they explained well, gently catch any factual gap or misconception with a direct citation [S#], "
        "and ask ONE natural, curious follow-up question to deepen their grasp.\n\n"
        "Respond strictly as JSON with keys:\n"
        "- coach_reply: string (2-3 warm, conversational human sentences reacting to their explanation)\n"
        "- what_you_nailed: array of 1-2 short strings citing [S#]\n"
        "- gentle_correction: string or null (1 crisp correction citing [S#] if inaccurate or missing a key constraint, else null)\n"
        "- follow_up_question: string (1 short, natural Socratic question)\n"
        "- concept_updates: array of objects {id, status ('solid'|'shaky'|'untouched'), confidence (0-100), note (short 6-10 word note)} for every concept in the concept list."
    )

    user_prompt = (
        f"Current Concept Map:\n{concepts_block}\n\n"
        f"Recent Conversation:\n{history_block or '(First turn)'}\n\n"
        f"Retrieved Study Note Passages:\n{sources_block}\n\n"
        f"Learner's Teach-Back Explanation:\n\"\"\"{explanation}\"\"\""
    )

    try:
        parsed = await call_gemini_json(api_key, system_instruction, user_prompt, temperature=0.35)
        updates_by_id = {
            str(u.get("id")): u for u in (parsed.get("concept_updates") or []) if u.get("id")
        }
        merged_updates = []
        for c in concepts:
            u = updates_by_id.get(c["id"])
            if u:
                status = str(u.get("status", c["status"])).lower()
                if status not in {"solid", "shaky", "untouched"}:
                    status = c["status"]
                conf = max(0, min(100, int(u.get("confidence", c["confidence"]))))
                merged_updates.append(
                    {
                        "id": c["id"],
                        "status": status,
                        "confidence": conf,
                        "note": str(u.get("note", c.get("note", ""))).strip()[:100],
                    }
                )
            else:
                merged_updates.append(
                    {
                        "id": c["id"],
                        "status": c["status"],
                        "confidence": c["confidence"],
                        "note": c.get("note", ""),
                    }
                )

        return {
            "coach_reply": str(parsed.get("coach_reply", "Great effort walking through that!")).strip(),
            "what_you_nailed": [str(x) for x in (parsed.get("what_you_nailed") or [])[:2]],
            "gentle_correction": (
                str(parsed["gentle_correction"]).strip()
                if parsed.get("gentle_correction")
                else None
            ),
            "follow_up_question": str(
                parsed.get("follow_up_question", "How would you test this edge case in practice?")
            ).strip(),
            "concept_updates": merged_updates,
            "retrieved_sources": retrieved,
            "mode": "gemini_live",
        }
    except Exception as exc:
        fallback = _guided_demo_evaluate(explanation, retrieved, concepts)
        fallback["retrieved_sources"] = retrieved
        fallback["warning"] = f"Gemini fallback triggered: {exc}"
        return fallback


async def generate_recall_drill(
    chunks: list[Chunk],
    concepts: list[dict],
    api_key: str | None,
) -> dict[str, Any]:
    """Create a targeted 1-minute recall prompt on the weakest concept."""
    weak = [c for c in concepts if c.get("status") != "solid"]
    target = weak[0] if weak else (concepts[0] if concepts else None)
    if not target:
        return {
            "concept_id": "general",
            "concept_title": "Core Idea",
            "question": "Summarize the single most important takeaway from your notes in two sentences.",
            "hint": "Focus on why it works, not just definitions.",
            "source_id": "S1",
            "mode": "guided_demo",
        }

    retrieved = retrieve_relevant_chunks(f"{target['title']} {target['summary']}", chunks, top_k=2)
    src_block = "\n".join(f"[{r['id']}] {r['text']}" for r in retrieved)

    if not api_key:
        return {
            "concept_id": target["id"],
            "concept_title": target["title"],
            "question": (
                f"Without peeking at your notes: what happens in '{target['title']}', "
                "and why does that rule/mechanism matter?"
            ),
            "hint": f"Think about {retrieved[0]['section'] if retrieved else target['title']}.",
            "source_id": retrieved[0]["id"] if retrieved else target.get("source_id", "S1"),
            "retrieved_sources": retrieved,
            "mode": "guided_demo",
        }

    system = (
        "Generate ONE concise, real-world recall challenge (no multiple choice) for a student. "
        "Return strict JSON: {\"question\": \"...\", \"hint\": \"...\"}."
    )
    prompt = f"Target concept: {target['title']}\nPassages:\n{src_block}"

    try:
        parsed = await call_gemini_json(api_key, system, prompt, temperature=0.45)
        return {
            "concept_id": target["id"],
            "concept_title": target["title"],
            "question": str(parsed.get("question", "")).strip(),
            "hint": str(parsed.get("hint", "")).strip(),
            "source_id": retrieved[0]["id"] if retrieved else target.get("source_id", "S1"),
            "retrieved_sources": retrieved,
            "mode": "gemini_live",
        }
    except Exception as exc:
        return {
            "concept_id": target["id"],
            "concept_title": target["title"],
            "question": f"In your own words, explain how '{target['title']}' works and what breaks without it.",
            "hint": target.get("summary", ""),
            "source_id": target.get("source_id", "S1"),
            "retrieved_sources": retrieved,
            "mode": "guided_demo",
            "warning": str(exc),
        }
