# Feynman — Teach-Back Study Studio

> **Explain your notes out loud. Catch blind spots before the exam does.**

Most AI study apps turn students into passive readers: you upload a PDF, the AI summarizes it, and you forget it ten minutes later. **Feynman** flips the workflow using the Feynman Technique, grounded Retrieval-Augmented Generation (RAG), and **Google Gemini**:

- **Teach Back in Your Own Words (Text or Voice):** Explain a concept naturally to **Maya**, your AI study partner, using typing or built-in Web Speech API dictation.
- **Explainable RAG Over Your Own Notes:** Upload `.md`, `.txt`, or `.pdf` notes (or try 3 curated packs). Every coaching turn runs BM25 + bigram retrieval over heading-aware chunks `[S1]`, `[S2]` and highlights exact matched keywords and relevance scores.
- **Misconception-First Coaching:** Instead of dumping a textbook essay, Maya celebrates what clicked, gently catches specific inaccuracies with direct `[S#]` citations from your notes, and asks **one** sharp Socratic follow-up question.
- **Live Concept Mastery Map & 1-Minute Recall Drills:** Tracks every core concept (`Solid`, `Shaky`, `Remaining`) in real time and targets weak spots with focused recall prompts.
- **Zero-Friction Live Mode:** Uses `GEMINI_API_KEY` on the server when configured, supports optional in-browser session keys (`sessionStorage`), and gracefully falls back to Guided RAG Demo mode if no key is attached yet.

## Tech Stack

- **Backend:** Python, FastAPI, `httpx` (Google Gemini REST API `gemini-2.5-flash`), custom pure-Python BM25 + bigram RAG engine, `pypdf`
- **Frontend:** Vanilla HTML/CSS/JS editorial study desk UI, SVG Concept Mastery Ring, Web Speech API voice input
- **Deployment:** Vercel Python Serverless (`vercel.json` + `api/index.py`) or any ASGI host (`uvicorn`)

## Run Locally

```bash
python -m pip install -r requirements.txt
# Optional: set GEMINI_API_KEY in .env or enter it in the UI header
uvicorn api.index:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Run Tests

```bash
pytest -v
```

## Deploy to Vercel

1. Push this repository to GitHub.
2. Import the repository in [Vercel](https://vercel.com/new).
3. Add `GEMINI_API_KEY` in **Project Settings -> Environment Variables**.
4. Deploy — Vercel automatically serves `public/` and routes `/api/*` to `api/index.py`.
