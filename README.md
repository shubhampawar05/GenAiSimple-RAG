# DocChat — a simple RAG system

Upload a document, then chat with it. Answers come only from your documents, with page citations.
Built while learning RAG in a GenAI cohort.

**Stack:** Node.js · Express · LangChain · OpenAI (embeddings + chat) · Qdrant (vector DB)

## How it works

```
INDEXING (once per document)           QUERYING (every question)
file → load → split into chunks        question → embed → search Qdrant (top 5)
     → embed (OpenAI) → store (Qdrant)          → prompt + chunks → LLM → streamed answer
```

| File | What it does |
|---|---|
| `rag.js` | The RAG core: loading, chunking, system prompt, retrieval, streaming answers |
| `db.js` | Qdrant: connect, store, search, list and delete documents |
| `server.js` | Web API + serves the UI |
| `public/` | The chat UI (plain HTML/CSS/JS) |

## Run locally

```bash
npm install
cp .env.example .env        # add your OPENAI_API_KEY
docker compose up -d        # starts Qdrant on :6333
npm start                   # http://localhost:3000
```

## Deploy to Render

Render can't run the Docker Qdrant, so production uses **Qdrant Cloud** (free tier).

1. **Qdrant Cloud:** sign up at https://cloud.qdrant.io, create a free cluster, and copy its **URL** and an **API key**.
2. **Push this project to GitHub** (`.env` is git-ignored, so your keys stay local).
3. **Render:** New → **Blueprint** → pick the repo. It reads `render.yaml` and asks for:
   - `OPENAI_API_KEY` — your OpenAI key
   - `QDRANT_URL`, `QDRANT_API_KEY` — from step 1
   - `APP_PASSWORD` — anything you like; visitors need it to use the site
4. Open the site, enter the password, and upload your documents again (the cloud DB starts empty).

Free-tier note: the service sleeps after ~15 minutes idle, so the first visit afterwards takes about a minute.
