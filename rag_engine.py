import io
import math
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "about", "from",
    "as", "into", "or", "and", "but", "if", "so", "than", "that", "this",
    "these", "those", "it", "its", "my", "your", "our", "their", "me",
    "you", "we", "they", "what", "which", "who", "where", "when", "why", "how",
    "can", "could", "would", "should", "will", "do", "does", "did", "please",
}


def extract_file_text(raw_bytes: bytes, filename: str) -> tuple[str, int | None]:
    """Extracts text from PDF or plain-text/code files."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        page_count = len(reader.pages)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(pages).strip(), page_count

    return raw_bytes.decode("utf-8", errors="ignore").strip(), None


def extract_youtube_video_id(url: str) -> str | None:
    """Extracts the 11-character YouTube video ID from standard, short, or Shorts URLs."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().replace("www.", "")
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid if len(vid) >= 6 else None
    if host in ("youtube.com", "m.youtube.com"):
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live"):
            return parts[1]
    return None


async def extract_url_source(url: str) -> tuple[str, str, str]:
    """Fetches either a YouTube transcript or a cleaned web article. Returns (title, text, source_type)."""
    clean_url = url.strip()
    if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
        clean_url = "https://" + clean_url

    video_id = extract_youtube_video_id(clean_url)
    if video_id:
        title = f"YouTube Video ({video_id})"
        async with httpx.AsyncClient() as client:
            try:
                oembed = await client.get(
                    f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json",
                    headers=HEADERS,
                    timeout=6.0,
                )
                if oembed.status_code == 200:
                    title = (oembed.json().get("title") or title).strip()
            except Exception:
                pass

        if YouTubeTranscriptApi is None:
            raise ValueError("youtube-transcript-api is not installed.")

        transcript_entries = None
        try:
            api = YouTubeTranscriptApi()
            if hasattr(api, "fetch"):
                fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB", "hi"])
                transcript_entries = [{"text": s.text, "start": s.start} for s in fetched]
            elif hasattr(YouTubeTranscriptApi, "get_transcript"):
                transcript_entries = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US", "en-GB", "hi"])
        except Exception as e:
            raise ValueError(f"Could not fetch captions for this YouTube video ({type(e).__name__}: {e}).")

        if not transcript_entries:
            raise ValueError("No transcript captions were available for this YouTube video.")

        lines = []
        for entry in transcript_entries:
            secs = int(entry.get("start", 0))
            mm, ss = divmod(secs, 60)
            txt = " ".join(str(entry.get("text", "")).split())
            if txt:
                lines.append(f"[{mm:02d}:{ss:02d}] {txt}")
        return title, "\n".join(lines), "youtube"

    async with httpx.AsyncClient() as client:
        resp = await client.get(clean_url, headers=HEADERS, timeout=12.0, follow_redirects=True)
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    page_title = (soup.title.string.strip() if soup.title and soup.title.string else urlparse(clean_url).netloc)
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "svg"]):
        tag.decompose()

    paragraphs = []
    for block in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        txt = " ".join(block.get_text(" ").split())
        if len(txt) >= 25:
            paragraphs.append(txt)

    full_text = "\n\n".join(paragraphs) if paragraphs else " ".join(soup.get_text(" ").split())
    if len(full_text.strip()) < 60:
        raise ValueError("Could not extract enough readable text from this webpage.")
    return page_title[:120], full_text[:120000], "web"


def chunk_text(text: str, chunk_size: int = 1100, overlap: int = 180, max_chunks: int = 80) -> list[str]:
    """Splits a source document into overlapping semantic chunks."""
    clean = re.sub(r"\r\n?", "\n", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]

    chunks = []
    start = 0
    total_len = len(clean)
    while start < total_len and len(chunks) < max_chunks:
        end = min(total_len, start + chunk_size)
        if end < total_len:
            split_at = clean.rfind("\n\n", start + int(chunk_size * 0.55), end)
            if split_at == -1:
                split_at = clean.rfind(". ", start + int(chunk_size * 0.55), end)
                if split_at != -1:
                    split_at += 1
            if split_at != -1 and split_at > start:
                end = split_at
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total_len:
            break
        start = max(end - overlap, start + 200)
    return chunks


def discover_embedding_model(ai_client) -> str | None:
    """Finds an active Gemini embedding model supported by the current API key."""
    preferred = ("gemini-embedding-001", "text-embedding-004")
    available = []
    try:
        for m in ai_client.models.list():
            name = m.name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if "embed" in name.lower() or "embedContent" in actions:
                available.append(name)
    except Exception:
        pass

    for p in preferred:
        if p in available:
            return p
    if available:
        return available[0]
    return "gemini-embedding-001"


def embed_texts(ai_client, model_name: str | None, texts: list[str]) -> list[list[float]]:
    """Computes vector embeddings in batches; returns empty vectors gracefully on failure."""
    if not texts or not model_name:
        return [[] for _ in texts]

    vectors: list[list[float]] = []
    batch_size = 20
    for i in range(0, len(texts), batch_size):
        batch = [t[:4000] for t in texts[i:i + batch_size]]
        try:
            resp = ai_client.models.embed_content(model=model_name, contents=batch)
            embs = getattr(resp, "embeddings", None) or []
            if len(embs) == len(batch):
                for e in embs:
                    vectors.append(list(getattr(e, "values", []) or []))
            else:
                vectors.extend([[] for _ in batch])
        except Exception as e:
            print(f"[EMBED WARN] Batch embed failed ({type(e).__name__}: {e}). Using lexical fallback.")
            vectors.extend([[] for _ in batch])
    return vectors


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) >= 2 and t not in STOPWORDS]


def _lexical_score(query_tokens: list[str], doc_text: str) -> float:
    if not query_tokens:
        return 0.0
    doc_lower = doc_text.lower()
    unique_q = set(query_tokens)
    hits = 0.0
    for token in unique_q:
        count = doc_lower.count(token)
        if count > 0:
            hits += 1.0 + min(count - 1, 3) * 0.25
    return hits / max(len(unique_q), 1)


def retrieve_top_chunks(
    query: str,
    chunks: list[dict],
    query_embedding: list[float] | None = None,
    top_k: int = 7,
) -> list[dict]:
    """Hybrid retriever combining cosine vector similarity with normalized lexical overlap."""
    if not chunks:
        return []

    query_tokens = _tokenize(query)
    broad_summary_intent = any(
        phrase in query.lower()
        for phrase in ("summarize", "summary", "overview", "key points", "main ideas", "all sources", "compare")
    )

    scored = []
    for ch in chunks:
        sem = _cosine_similarity(query_embedding or [], ch.get("embedding") or [])
        lex = _lexical_score(query_tokens, ch.get("content", ""))
        if sem > 0:
            final_score = (0.72 * sem) + (0.28 * min(lex, 1.5))
        else:
            final_score = lex
        scored.append((final_score, ch))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    # For broad summary questions, ensure every selected source contributes at least 1 chunk
    if broad_summary_intent:
        selected = []
        seen_ids = set()
        by_source: dict[str, list[dict]] = {}
        for _, ch in scored:
            by_source.setdefault(ch["source_id"], []).append(ch)
        for src_chunks in by_source.values():
            first = src_chunks[0]
            selected.append(first)
            seen_ids.add(first["id"])
        for _, ch in scored:
            if len(selected) >= top_k:
                break
            if ch["id"] not in seen_ids:
                selected.append(ch)
                seen_ids.add(ch["id"])
        return selected[:top_k]

    return [ch for _, ch in scored[:top_k]]
