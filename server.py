import asyncio
import json
import os
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError

from notebook_db import (
    init_db,
    create_notebook,
    list_notebooks,
    get_notebook,
    delete_notebook,
    add_source_with_chunks,
    delete_source,
    get_chunks_for_sources,
    save_message,
    clear_messages,
)
from rag_engine import (
    extract_file_text,
    extract_url_source,
    chunk_text,
    discover_embedding_model,
    embed_texts,
    retrieve_top_chunks,
)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts"}
NO_AFC_CONFIG = types.AutomaticFunctionCallingConfig(disable=True)


def load_api_key() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "GEMINI_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val

    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key.strip()
    raise RuntimeError("GEMINI_API_KEY not found. Add it to notebooklm_clone/.env")


API_KEY = load_api_key()
ai_client = genai.Client(api_key=API_KEY)
init_db()


def get_flash_models() -> list[str]:
    excluded = ("image", "audio", "tts", "live", "native", "embedding", "robotics", "computer")
    candidates = ["gemini-3.8-flash"]
    try:
        for m in ai_client.models.list():
            name = m.name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            if "flash" in name.lower() and not any(b in name.lower() for b in excluded):
                if name not in candidates:
                    candidates.append(name)
    except Exception as e:
        print(f"[WARN] Could not list models: {type(e).__name__}: {e}")

    for fb in ("gemini-2.5-flash", "gemini-2.0-flash"):
        if fb not in candidates:
            candidates.append(fb)
    return candidates[:5]


FLASH_MODELS = get_flash_models()
EMBED_MODEL = discover_embedding_model(ai_client)
print(f"[KEY] API Key Loaded: {API_KEY[:6]}...{API_KEY[-4:]}")
print(f"[MODELS] Flash Chain: {FLASH_MODELS}")
print(f"[EMBED] Embedding Model: {EMBED_MODEL}")

app = FastAPI(title="NotebookLM Clone API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateNotebookRequest(BaseModel):
    title: str = "Untitled Notebook"


class AddUrlRequest(BaseModel):
    url: str


class AddTextRequest(BaseModel):
    title: str
    content: str


class ChatRequest(BaseModel):
    question: str
    selected_source_ids: list[str] = []


def sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def build_rag_prompt(question: str, cited_chunks: list[dict], history: list[dict]) -> str:
    blocks = []
    for c in cited_chunks:
        blocks.append(
            f"Passage [{c['id']}] | Source: {c['source_title']} ({c['source_type']})\n"
            f"{c['excerpt']}"
        )
    context_text = "\n\n---\n\n".join(blocks)

    history_text = ""
    if history:
        recent = history[-4:]
        lines = [f"{m['role'].upper()}: {m['content'][:280]}" for m in recent]
        history_text = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

    return f"""You are a source-grounded AI research assistant (like Google NotebookLM).
Answer ONLY using the numbered source passages below. Never invent facts outside these sources.

{history_text}SOURCE PASSAGES:
{context_text}

USER QUESTION: {question}

RULES:
1. Synthesize a clear, well-structured Markdown response grounded strictly in the SOURCE PASSAGES.
2. Place inline passage citations like [1] or [2][4] right after every factual claim.
3. If multiple sources discuss the topic, compare or connect them clearly.
4. If the selected sources do not contain the answer, state that transparently.
"""


@app.get("/")
async def serve_frontend():
    index_file = Path("index.html")
    if index_file.exists():
        return FileResponse(index_file, media_type="text/html; charset=utf-8")
    return {"status": "NotebookLM Clone API is live", "models": FLASH_MODELS}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/api/notebooks")
async def api_list_notebooks():
    notebooks = await asyncio.to_thread(list_notebooks)
    if not notebooks:
        first = await asyncio.to_thread(create_notebook, "My First Research Notebook")
        notebooks = [first]
    return {"notebooks": notebooks}


@app.post("/api/notebooks")
async def api_create_notebook(req: CreateNotebookRequest):
    nb = await asyncio.to_thread(create_notebook, req.title)
    return {"notebook": nb}


@app.get("/api/notebooks/{notebook_id}")
async def api_get_notebook(notebook_id: str):
    nb = await asyncio.to_thread(get_notebook, notebook_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return nb


@app.delete("/api/notebooks/{notebook_id}")
async def api_delete_notebook(notebook_id: str):
    deleted = await asyncio.to_thread(delete_notebook, notebook_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return {"deleted": True}


@app.delete("/api/notebooks/{notebook_id}/messages")
async def api_clear_messages(notebook_id: str):
    await asyncio.to_thread(clear_messages, notebook_id)
    return {"cleared": True}


@app.post("/api/notebooks/{notebook_id}/sources/upload")
async def api_upload_source(notebook_id: str, file: UploadFile = File(...)):
    nb = await asyncio.to_thread(get_notebook, notebook_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")

    filename = Path(file.filename or "document.txt").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds 15 MB limit.")

    try:
        text, pages = await asyncio.to_thread(extract_file_text, raw_bytes, filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}")

    if not text.strip():
        raise HTTPException(status_code=400, detail="No selectable text found in this file.")

    chunks = chunk_text(text)
    embeddings = await asyncio.to_thread(embed_texts, ai_client, EMBED_MODEL, chunks)
    source_type = f"pdf ({pages}p)" if pages else ext.lstrip(".")
    saved = await asyncio.to_thread(
        add_source_with_chunks,
        notebook_id,
        filename,
        source_type,
        filename,
        len(text),
        chunks,
        embeddings,
    )
    print(f"[INGEST] File '{filename}' -> {len(chunks)} chunks embedded")
    return {"source": saved}


@app.post("/api/notebooks/{notebook_id}/sources/url")
async def api_add_url_source(notebook_id: str, req: AddUrlRequest):
    nb = await asyncio.to_thread(get_notebook, notebook_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")

    try:
        title, text, src_type = await extract_url_source(req.url)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    chunks = chunk_text(text)
    embeddings = await asyncio.to_thread(embed_texts, ai_client, EMBED_MODEL, chunks)
    saved = await asyncio.to_thread(
        add_source_with_chunks,
        notebook_id,
        title,
        src_type,
        req.url.strip(),
        len(text),
        chunks,
        embeddings,
    )
    print(f"[INGEST] URL ({src_type}) '{title}' -> {len(chunks)} chunks embedded")
    return {"source": saved}


@app.post("/api/notebooks/{notebook_id}/sources/text")
async def api_add_text_source(notebook_id: str, req: AddTextRequest):
    nb = await asyncio.to_thread(get_notebook, notebook_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")

    content = req.content.strip()
    if len(content) < 20:
        raise HTTPException(status_code=400, detail="Please paste at least 20 characters of text.")

    chunks = chunk_text(content)
    embeddings = await asyncio.to_thread(embed_texts, ai_client, EMBED_MODEL, chunks)
    saved = await asyncio.to_thread(
        add_source_with_chunks,
        notebook_id,
        req.title.strip() or "Pasted Notes",
        "note",
        "manual",
        len(content),
        chunks,
        embeddings,
    )
    print(f"[INGEST] Text '{saved['title']}' -> {len(chunks)} chunks embedded")
    return {"source": saved}


@app.delete("/api/notebooks/{notebook_id}/sources/{source_id}")
async def api_delete_source(notebook_id: str, source_id: str):
    deleted = await asyncio.to_thread(delete_source, notebook_id, source_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Source not found")
    return {"deleted": True}


@app.post("/api/notebooks/{notebook_id}/chat")
async def api_chat(notebook_id: str, req: ChatRequest):
    nb = await asyncio.to_thread(get_notebook, notebook_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")

    async def event_generator():
        question = req.question.strip()
        if not question:
            yield sse_event({"type": "error", "text": "Question cannot be empty."})
            yield sse_event({"type": "done"})
            return

        if not nb["sources"]:
            yield sse_event({"type": "error", "text": "Add at least one PDF, URL, YouTube video, or note in the Sources panel first."})
            yield sse_event({"type": "done"})
            return

        selected_ids = req.selected_source_ids or [s["id"] for s in nb["sources"]]
        yield sse_event({"type": "status", "text": f"Searching across {len(selected_ids)} selected source(s)..."})

        all_chunks = await asyncio.to_thread(get_chunks_for_sources, notebook_id, selected_ids)
        if not all_chunks:
            yield sse_event({"type": "error", "text": "No chunks found for the selected sources."})
            yield sse_event({"type": "done"})
            return

        q_vecs = await asyncio.to_thread(embed_texts, ai_client, EMBED_MODEL, [question])
        query_embedding = q_vecs[0] if q_vecs else []

        top_chunks = retrieve_top_chunks(question, all_chunks, query_embedding, top_k=7)
        citations = [
            {
                "id": idx,
                "source_id": ch["source_id"],
                "source_title": ch["source_title"],
                "source_type": ch["source_type"],
                "origin": ch["origin"],
                "chunk_index": ch["chunk_index"] + 1,
                "excerpt": ch["content"],
            }
            for idx, ch in enumerate(top_chunks, start=1)
        ]

        yield sse_event({"type": "citations", "citations": citations})
        yield sse_event({"type": "status", "text": f"Synthesizing grounded answer from {len(citations)} passages..."})

        prompt = build_rag_prompt(question, citations, nb["messages"])
        full_answer = ""
        last_error = ""

        for model_name in FLASH_MODELS:
            try:
                stream = ai_client.models.generate_content_stream(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        automatic_function_calling=NO_AFC_CONFIG,
                    ),
                )
                for chunk in stream:
                    if chunk.text:
                        full_answer += chunk.text
                        yield sse_event({"type": "token", "text": chunk.text})
                        await asyncio.sleep(0)
                if full_answer:
                    break
            except (ServerError, APIError) as e:
                last_error = f"HTTP {e.code}: {e.message}"
                if full_answer:
                    break
                continue
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                break

        if not full_answer:
            yield sse_event({"type": "error", "text": f"Synthesis failed ({last_error or 'models busy'})."})
            yield sse_event({"type": "done"})
            return

        await asyncio.to_thread(save_message, notebook_id, "user", question, [])
        await asyncio.to_thread(save_message, notebook_id, "assistant", full_answer, citations)
        yield sse_event({"type": "done"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8001"))
    host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    uvicorn.run("server:app", host=host, port=port, reload=not bool(os.getenv("PORT")))
