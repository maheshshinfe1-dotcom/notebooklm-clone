import asyncio
import json
import re
from google.genai import types
from google.genai.errors import APIError, ServerError

try:
    import edge_tts
except ImportError:
    edge_tts = None

NO_AFC_CONFIG = types.AutomaticFunctionCallingConfig(disable=True)

HOST_VOICES = {
    "Alex": "en-US-AndrewNeural",
    "Maya": "en-US-AvaNeural",
}

PODCAST_STYLES = {
    "brief": {
        "label": "Quick Brief",
        "turns": "8 to 10",
        "guidance": "Keep it punchy, crisp, and high-signal (~1 to 1.5 minutes). Cover the core facts and key takeaway quickly.",
    },
    "deep_dive": {
        "label": "Deep Dive",
        "turns": "14 to 16",
        "guidance": "Go deep like NotebookLM's Audio Overview (~2.5 to 3 minutes). Unpack nuances, numbers, examples, and why they matter with natural back-and-forth banter.",
    },
    "debate": {
        "label": "Debate",
        "turns": "12 to 14",
        "guidance": "Frame it as a lively, respectful debate (~2 minutes) where Alex and Maya examine trade-offs, strengths, caveats, and different angles found in the sources.",
    },
}


def _clean_for_speech(text: str) -> str:
    """Strips markdown syntax and stage directions so neural voices read cleanly."""
    s = re.sub(r"\[[^\]]*\]", "", text or "")
    s = re.sub(r"\*[^*]{1,25}\*", "", s)
    s = s.replace("**", "").replace("__", "").replace("`", "").replace("#", "")
    s = " ".join(s.split()).strip()
    return s


def _strip_id3(data: bytes) -> bytes:
    """Removes an optional leading ID3v2 header so concatenated MP3 frames play seamlessly."""
    if len(data) > 10 and data[:3] == b"ID3":
        size = (
            ((data[6] & 0x7F) << 21)
            | ((data[7] & 0x7F) << 14)
            | ((data[8] & 0x7F) << 7)
            | (data[9] & 0x7F)
        )
        return data[10 + size:]
    return data


def generate_podcast_script(
    ai_client,
    flash_models: list[str],
    context_text: str,
    source_titles: list[str],
    style: str = "deep_dive",
    custom_focus: str = "",
) -> dict:
    """Generates a structured two-host podcast script grounded strictly in the notebook sources."""
    cfg = PODCAST_STYLES.get(style, PODCAST_STYLES["deep_dive"])
    focus_line = f"USER FOCUS DIRECTION: {custom_focus.strip()}\n" if custom_focus.strip() else ""

    prompt = (
        "You are an award-winning podcast producer creating a two-host 'Audio Overview' like Google NotebookLM.\n"
        f"STYLE: {cfg['label']} - {cfg['guidance']}\n"
        f"LENGTH: Write exactly {cfg['turns']} alternating dialogue turns between two hosts named 'Alex' and 'Maya'.\n"
        f"{focus_line}"
        "STRICT RULES:\n"
        "1. Base EVERY fact, name, number, and insight strictly on the SOURCE CONTENT below. Never invent outside facts.\n"
        "2. Make the conversation sound genuinely human, warm, and engaging?short sentences, natural reactions, clear explanations, zero robotic phrasing.\n"
        "3. Do NOT include stage directions like [laughs] or *pauses* or markdown formatting inside dialogue lines.\n"
        "4. Keep each turn between 1 and 3 spoken sentences (roughly 20 to 45 words per turn).\n"
        "5. Return ONLY valid JSON with this exact schema:\n"
        '{"title": "Catchy 4-8 word episode title", "summary": "1-2 sentence episode summary", '
        '"dialogue": [{"speaker": "Alex", "text": "..."}, {"speaker": "Maya", "text": "..."}]}\n\n'
        f"SOURCES ({len(source_titles)}): {', '.join(source_titles)}\n\n"
        f"SOURCE CONTENT:\n{context_text[:22000]}"
    )

    last_error = ""
    for model_name in flash_models:
        try:
            resp = ai_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.55,
                    automatic_function_calling=NO_AFC_CONFIG,
                ),
            )
            data = json.loads(resp.text)
            raw_turns = data.get("dialogue") or []
            cleaned_turns = []
            for idx, item in enumerate(raw_turns):
                speaker_raw = str(item.get("speaker", "")).strip().lower()
                speaker = "Maya" if "maya" in speaker_raw else ("Alex" if "alex" in speaker_raw else ("Alex" if idx % 2 == 0 else "Maya"))
                text = _clean_for_speech(str(item.get("text", "")))
                if text:
                    cleaned_turns.append({"speaker": speaker, "text": text})
            if len(cleaned_turns) >= 4:
                print(f"[PODCAST] Script generated with {model_name} ({len(cleaned_turns)} turns)")
                return {
                    "title": str(data.get("title") or "Audio Overview").strip()[:100],
                    "summary": str(data.get("summary") or "").strip()[:300],
                    "dialogue": cleaned_turns[:18],
                }
        except (ServerError, APIError) as e:
            last_error = f"HTTP {e.code}: {e.message}"
            print(f"[PODCAST WARN] {model_name} failed -> {last_error}")
            continue
        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"[PODCAST WARN] Script parse failed on {model_name} -> {last_error}")
            continue

    raise RuntimeError(last_error or "Could not generate podcast script.")


async def _synthesize_turn(text: str, voice: str, semaphore: asyncio.Semaphore) -> tuple[bytes, float]:
    """Synthesizes a single dialogue line into raw MP3 bytes + measured duration in seconds."""
    if edge_tts is None:
        return b"", 0.0

    async with semaphore:
        for attempt in range(2):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate="+2%")
                audio_chunks = []
                last_end_sec = 0.0
                async for chunk in comm.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        audio_chunks.append(chunk["data"])
                    elif ctype in ("WordBoundary", "SentenceBoundary"):
                        offset = chunk.get("offset", 0)
                        duration = chunk.get("duration", 0)
                        end_sec = (offset + duration) / 10_000_000.0
                        if end_sec > last_end_sec:
                            last_end_sec = end_sec

                raw_mp3 = _strip_id3(b"".join(audio_chunks))
                if raw_mp3:
                    # Edge TTS emits 24kHz 48kbps MP3 (6000 bytes/sec)
                    est_dur = len(raw_mp3) / 6000.0
                    dur = max(last_end_sec, est_dur) if last_end_sec > 0 else est_dur
                    return raw_mp3, round(dur, 2)
            except Exception as e:
                print(f"[TTS WARN] Attempt {attempt + 1} failed ({type(e).__name__}: {e})")
                await asyncio.sleep(0.35)
    return b"", 0.0


async def synthesize_podcast_audio(dialogue: list[dict]) -> tuple[bytes, list[dict], float]:
    """Synthesizes all turns with dual neural voices, stitches MP3 bytes, and adds timestamps."""
    semaphore = asyncio.Semaphore(2)
    tasks = [
        _synthesize_turn(
            turn["text"],
            HOST_VOICES.get(turn["speaker"], HOST_VOICES["Alex"]),
            semaphore,
        )
        for turn in dialogue
    ]
    results = await asyncio.gather(*tasks)

    stitched = bytearray()
    timed_dialogue = []
    cursor = 0.0
    for turn, (mp3_bytes, dur) in zip(dialogue, results):
        start_sec = round(cursor, 2)
        if mp3_bytes:
            stitched.extend(mp3_bytes)
            cursor += dur
        else:
            # Estimate speaking duration (~2.6 words/sec) for transcript fallback
            est = max(2.0, round(len(turn["text"].split()) / 2.6, 2))
            cursor += est
        timed_dialogue.append({
            "speaker": turn["speaker"],
            "text": turn["text"],
            "start": start_sec,
            "end": round(cursor, 2),
        })

    total_duration = round(cursor, 2)
    print(f"[PODCAST] Stitched MP3: {len(stitched)} bytes (~{total_duration}s)")
    return bytes(stitched), timed_dialogue, total_duration
