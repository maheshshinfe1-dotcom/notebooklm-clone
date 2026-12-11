import asyncio
import json
import os
import re
from pathlib import Path
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import APIError, ServerError

from auth import (
    create_access_token,
    decode_access_token,
    extract_bearer_token,
    hash_password,
    verify_password,
)
from notebook_db import (
    init_db,
    get_storage_backend,
    create_user,
    get_user_by_email,
    get_user_by_id,
    create_notebook,
    list_notebooks,
    get_notebook,
    set_notebook_share,
    get_shared_notebook,
    delete_notebook,
    add_source_with_chunks,
    delete_source,
    get_chunks_for_sources,
    save_message,
    clear_messages,
    create_note,
    delete_note,
    create_podcast,
    get_podcast_audio,
    get_shared_podcast_audio,
    delete_podcast,
)
from podcast_engine import (
    PODCAST_STYLES,
    generate_podcast_script,
    synthesize_podcast_audio,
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

STUDIO_TOOLS = {
    "study_guide": {
        "label": "Study Guide",
        "instruction": (
            "Create a comprehensive, well-structured Study Guide grounded strictly in the provided sources. "
            "Include:\n"
            "## 1. Core Concepts & Key Themes\n"
            "## 2. Glossary of Important Terms\n"
            "## 3. Short-Answer Review Questions (with concise answer key)\n"
            "## 4. Deep-Dive Synthesis Prompts\n"
            "Cite source titles in parentheses where helpful."
        ),
    },
    "briefing": {
        "label": "Briefing Doc",
        "instruction": (
            "Write a crisp Executive Briefing Document grounded strictly in the provided sources. "
            "Include:\n"
            "## Executive Summary\n"
            "## Key Facts, Figures & Details\n"
            "## Main Takeaways & Implications\n"
            "## Open Questions or Gaps\n"
            "Use scannable bullet points and concrete numbers/names from the sources."
        ),
    },
    "faq": {
        "label": "FAQ Sheet",
        "instruction": (
            "Generate a practical FAQ Sheet with 8 to 10 high-value Questions and Answers grounded strictly "
            "in the provided sources. Format each item with a bold `### Q:` heading followed by a clear, "
            "evidence-backed answer."
        ),
    },
    "timeline": {
        "label": "Timeline",
        "instruction": (
            "Build a clear Chronological Timeline or Ordered Sequence grounded strictly in the provided sources. "
            "List every specific date, period, milestone, or sequential step mentioned across the sources in "
            "Markdown bullet or table format, noting which source mentions each item. If dates are sparse, "
            "organize by logical progression or stages."
        ),
    },
}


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
    raise RuntimeError("GEMINI_API_KEY not found. Add it to NOTEBOOK/.env")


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


class SignupRequest(BaseModel):
    email: str
    password: str
    name: str = ""


class LoginRequest(BaseModel):
    email: str
    password: str


class CreateNotebookRequest(BaseModel):
    title: str = "Untitled Notebook"


class ShareToggleRequest(BaseModel):
    enabled: bool = True


class AddUrlRequest(BaseModel):
    url: str


class AddTextRequest(BaseModel):
    title: str
    content: str


class ChatRequest(BaseModel):
    question: str
    selected_source_ids: list[str] = []


class StudioGenerateRequest(BaseModel):
    tool: str
    selected_source_ids: list[str] = []


class CreateNoteRequest(BaseModel):
    title: str
    content: str
    note_type: str = "note"


class PodcastGenerateRequest(BaseModel):
    style: str = "deep_dive"
    custom_focus: str = ""
    selected_source_ids: list[str] = []


async def get_optional_user(authorization: str | None = Header(default=None)) -> dict | None:
    token = extract_bearer_token(authorization)
    if not token:
        return None
    payload = decode_access_token(token)
    if not payload or not payload.get("sub"):
        return None
    return await asyncio.to_thread(get_user_by_id, payload["sub"])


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


def collect_studio_context(all_chunks: list[dict], max_chars: int = 26000) -> str:
    by_source: dict[str, list[dict]] = {}
    for ch in all_chunks:
        by_source.setdefault(ch["source_id"], []).append(ch)

    buckets = list(by_source.values())
    max_depth = max((len(b) for b in buckets), default=0)

    blocks = []
    used_chars = 0
    for depth in range(max_depth):
        for bucket in buckets:
            if depth >= len(bucket):
                continue
            ch = bucket[depth]
            entry = (
                f"=== Source: {ch['source_title']} ({ch['source_type']}, Passage #{ch['chunk_index'] + 1}) ===\n"
                f"{ch['content']}"
            )
            if used_chars + len(entry) > max_chars and blocks:
                return "\n\n".join(blocks)
            blocks.append(entry)
            used_chars += len(entry)
    return "\n\n".join(blocks)


def generate_text_with_failover(prompt: str, temperature: float = 0.25) -> str:
    last_error = ""
    for model_name in FLASH_MODELS:
        try:
            resp = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    automatic_function_calling=NO_AFC_CONFIG,
                ),
            )
            text = (resp.text or "").strip()
            if text:
                print(f"[STUDIO OK] Generated using {model_name}")
                return text
        except (ServerError, APIError) as e:
            last_error = f"HTTP {e.code}: {e.message}"
            print(f"[STUDIO WARN] {model_name} failed -> {last_error}")
            continue
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            break
    raise RuntimeError(last_error or "All Gemini models failed to respond.")


@app.get("/")
async def serve_frontend():
    index_file = Path("index.html")
    if index_file.exists():
        return FileResponse(index_file, media_type="text/html; charset=utf-8")
    return {"status": "NotebookLM Clone API is live", "models": FLASH_MODELS}


@app.get("/share/{share_id}")
async def serve_shared_frontend(share_id: str):
    index_file = Path("index.html")
    if index_file.exists():
        return FileResponse(index_file, media_type="text/html; charset=utf-8")
    raise HTTPException(status_code=404, detail="Frontend not found")


@app.head("/", include_in_schema=False)
async def health_head():
    return Response(status_code=200)


@app.get("/api/health")
async def api_health():
    return {
        "status": "ok",
        "storage": get_storage_backend(),
        "models": FLASH_MODELS,
        "embed_model": EMBED_MODEL,
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


# ==========================================
# AUTHENTICATION ENDPOINTS
# ==========================================
@app.post("/api/auth/signup")
async def api_signup(req: SignupRequest):
    email = req.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")

    existing = await asyncio.to_thread(get_user_by_email, email)
    if existing:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    pw_hash = await asyncio.to_thread(hash_password, req.password)
    user = await asyncio.to_thread(create_user, email, req.name, pw_hash)
    token = create_access_token(user["id"], user["email"], user["name"])
    return {"token": token, "user": user}


@app.post("/api/auth/login")
async def api_login(req: LoginRequest):
    email = req.email.strip().lower()
    record = await asyncio.to_thread(get_user_by_email, email)
    if not record or not verify_password(req.password, record["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    user = {
        "id": record["id"],
        "email": record["email"],
        "name": record["name"],
        "created_at": record["created_at"],
    }
    token = create_access_token(user["id"], user["email"], user["name"])
    return {"token": token, "user": user}


@app.get("/api/auth/me")
async def api_auth_me(user: dict | None = Depends(get_optional_user)):
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {"user": user}


# ==========================================
# NOTEBOOKS (SCOPED BY OWNER OR GUEST)
# ==========================================
@app.get("/api/notebooks")
async def api_list_notebooks(user: dict | None = Depends(get_optional_user)):
    owner_id = user["id"] if user else None
    notebooks = await asyncio.to_thread(list_notebooks, owner_id)
    if not notebooks:
        default_title = f"{user['name']}'s Research Notebook" if user else "Guest Research Notebook"
        first = await asyncio.to_thread(create_notebook, default_title, owner_id)
        notebooks = [first]
    return {"notebooks": notebooks}


@app.post("/api/notebooks")
async def api_create_notebook(req: CreateNotebookRequest, user: dict | None = Depends(get_optional_user)):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(create_notebook, req.title, owner_id)
    return {"notebook": nb}


@app.get("/api/notebooks/{notebook_id}")
async def api_get_notebook(notebook_id: str, user: dict | None = Depends(get_optional_user)):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return nb


@app.delete("/api/notebooks/{notebook_id}")
async def api_delete_notebook(notebook_id: str, user: dict | None = Depends(get_optional_user)):
    owner_id = user["id"] if user else None
    deleted = await asyncio.to_thread(delete_notebook, notebook_id, owner_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Notebook not found")
    return {"deleted": True}


@app.post("/api/notebooks/{notebook_id}/share")
async def api_toggle_share(
    notebook_id: str,
    req: ShareToggleRequest,
    request: Request,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    existing = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Notebook not found")

    share_id = await asyncio.to_thread(set_notebook_share, notebook_id, owner_id, req.enabled)
    base_url = str(request.base_url).rstrip("/")
    share_url = f"{base_url}/share/{share_id}" if share_id else None
    return {"share_id": share_id, "share_url": share_url}


@app.get("/api/shared/{share_id}")
async def api_get_shared_notebook(share_id: str):
    nb = await asyncio.to_thread(get_shared_notebook, share_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Shared notebook not found or link was disabled.")
    return nb


@app.get("/api/shared/{share_id}/podcasts/{podcast_id}/audio")
async def api_get_shared_podcast_audio(share_id: str, podcast_id: str, download: int = 0):
    result = await asyncio.to_thread(get_shared_podcast_audio, share_id, podcast_id)
    if not result:
        raise HTTPException(status_code=404, detail="Shared podcast audio not found")
    title, audio_bytes = result
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "audio-overview"
    disposition = "attachment" if download else "inline"
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": f'{disposition}; filename="{slug}.mp3"',
            "Cache-Control": "no-cache",
        },
    )


@app.delete("/api/notebooks/{notebook_id}/messages")
async def api_clear_messages(notebook_id: str, user: dict | None = Depends(get_optional_user)):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    await asyncio.to_thread(clear_messages, notebook_id)
    return {"cleared": True}


@app.post("/api/notebooks/{notebook_id}/sources/upload")
async def api_upload_source(
    notebook_id: str,
    file: UploadFile = File(...),
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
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
async def api_add_url_source(
    notebook_id: str,
    req: AddUrlRequest,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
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
async def api_add_text_source(
    notebook_id: str,
    req: AddTextRequest,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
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
async def api_delete_source(
    notebook_id: str,
    source_id: str,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    deleted = await asyncio.to_thread(delete_source, notebook_id, source_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Source not found")
    return {"deleted": True}


# ==========================================
# STUDIO GENERATORS & PERSISTENT NOTES
# ==========================================
@app.post("/api/notebooks/{notebook_id}/studio/generate")
async def api_studio_generate(
    notebook_id: str,
    req: StudioGenerateRequest,
    user: dict | None = Depends(get_optional_user),
):
    tool_cfg = STUDIO_TOOLS.get(req.tool)
    if not tool_cfg:
        raise HTTPException(status_code=400, detail=f"Unknown studio tool '{req.tool}'.")

    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    if not nb["sources"]:
        raise HTTPException(status_code=400, detail="Add at least one source before generating Studio outputs.")

    selected_ids = req.selected_source_ids or [s["id"] for s in nb["sources"]]
    chunks = await asyncio.to_thread(get_chunks_for_sources, notebook_id, selected_ids)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks found for the selected sources.")

    source_titles = sorted({c["source_title"] for c in chunks})
    context_text = collect_studio_context(chunks)
    prompt = (
        f"You are Google NotebookLM Studio.\n"
        f"TASK: {tool_cfg['instruction']}\n\n"
        f"STRICT GROUNDING RULE: Base every fact, figure, date, and claim strictly on the SOURCES below. "
        f"Never invent outside facts.\n\n"
        f"SELECTED SOURCES ({len(source_titles)}): {', '.join(source_titles)}\n\n"
        f"SOURCE CONTENT:\n{context_text}"
    )

    try:
        generated_md = await asyncio.to_thread(generate_text_with_failover, prompt, 0.25)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Studio generation failed: {e}")

    suffix = source_titles[0][:40] if len(source_titles) == 1 else f"{len(source_titles)} sources"
    note_title = f"{tool_cfg['label']} - {suffix}"
    saved_note = await asyncio.to_thread(create_note, notebook_id, note_title, req.tool, generated_md)
    return {"note": saved_note}


@app.post("/api/notebooks/{notebook_id}/notes")
async def api_create_note(
    notebook_id: str,
    req: CreateNoteRequest,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="Note content cannot be empty.")

    allowed_types = {"note", "pinned", "study_guide", "briefing", "faq", "timeline"}
    note_type = req.note_type if req.note_type in allowed_types else "note"
    saved = await asyncio.to_thread(create_note, notebook_id, req.title, note_type, req.content.strip())
    return {"note": saved}


@app.delete("/api/notebooks/{notebook_id}/notes/{note_id}")
async def api_delete_note(
    notebook_id: str,
    note_id: str,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    deleted = await asyncio.to_thread(delete_note, notebook_id, note_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Note not found")
    return {"deleted": True}


# ==========================================
# AUDIO OVERVIEW (TWO-HOST AI PODCAST)
# ==========================================
@app.post("/api/notebooks/{notebook_id}/podcast/generate")
async def api_generate_podcast(
    notebook_id: str,
    req: PodcastGenerateRequest,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    if not nb["sources"]:
        raise HTTPException(status_code=400, detail="Add at least one source before generating an Audio Overview.")

    style = req.style if req.style in PODCAST_STYLES else "deep_dive"
    selected_ids = req.selected_source_ids or [s["id"] for s in nb["sources"]]
    chunks = await asyncio.to_thread(get_chunks_for_sources, notebook_id, selected_ids)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks found for the selected sources.")

    source_titles = sorted({c["source_title"] for c in chunks})
    context_text = collect_studio_context(chunks, max_chars=22000)

    try:
        script = await asyncio.to_thread(
            generate_podcast_script,
            ai_client,
            FLASH_MODELS,
            context_text,
            source_titles,
            style,
            req.custom_focus,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Podcast script generation failed: {e}")

    audio_bytes, timed_dialogue, total_duration = await synthesize_podcast_audio(script["dialogue"])
    saved = await asyncio.to_thread(
        create_podcast,
        notebook_id,
        script["title"],
        style,
        script["summary"],
        timed_dialogue,
        audio_bytes,
        total_duration,
    )
    return {"podcast": saved}


@app.get("/api/notebooks/{notebook_id}/podcasts/{podcast_id}/audio")
async def api_get_podcast_audio(
    notebook_id: str,
    podcast_id: str,
    download: int = 0,
    token: str = "",
    authorization: str | None = Header(default=None),
):
    raw_token = extract_bearer_token(authorization) or token.strip()
    owner_id = None
    if raw_token:
        payload = decode_access_token(raw_token)
        if payload and payload.get("sub"):
            owner_id = payload["sub"]

    result = await asyncio.to_thread(get_podcast_audio, notebook_id, podcast_id, owner_id)
    if not result:
        raise HTTPException(status_code=404, detail="Podcast audio not found")
    title, audio_bytes = result
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "audio-overview"
    disposition = "attachment" if download else "inline"
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={
            "Content-Disposition": f'{disposition}; filename="{slug}.mp3"',
            "Cache-Control": "no-cache",
        },
    )


@app.delete("/api/notebooks/{notebook_id}/podcasts/{podcast_id}")
async def api_delete_podcast(
    notebook_id: str,
    podcast_id: str,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
    if not nb:
        raise HTTPException(status_code=404, detail="Notebook not found")
    deleted = await asyncio.to_thread(delete_podcast, notebook_id, podcast_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Podcast not found")
    return {"deleted": True}


@app.post("/api/notebooks/{notebook_id}/chat")
async def api_chat(
    notebook_id: str,
    req: ChatRequest,
    user: dict | None = Depends(get_optional_user),
):
    owner_id = user["id"] if user else None
    nb = await asyncio.to_thread(get_notebook, notebook_id, owner_id)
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
