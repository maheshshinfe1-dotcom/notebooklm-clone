import base64
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

DB_PATH = Path("notebooks.db")


def _load_database_url() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "DATABASE_URL":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val

    url = (os.getenv("DATABASE_URL") or "").strip().strip('"').strip("'")
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url


DATABASE_URL = _load_database_url()
USE_POSTGRES = bool(DATABASE_URL and psycopg is not None)


def get_storage_backend() -> str:
    return "postgres" if USE_POSTGRES else "sqlite"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sqlite_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _pg_conn():
    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
        connect_timeout=10,
    )


def init_db() -> None:
    global USE_POSTGRES
    if USE_POSTGRES:
        try:
            with _pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            id TEXT PRIMARY KEY,
                            email TEXT UNIQUE NOT NULL,
                            name TEXT NOT NULL,
                            password_hash TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS notebooks (
                            id TEXT PRIMARY KEY,
                            title TEXT NOT NULL,
                            owner_id TEXT,
                            share_id TEXT,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute("ALTER TABLE notebooks ADD COLUMN IF NOT EXISTS owner_id TEXT")
                    cur.execute("ALTER TABLE notebooks ADD COLUMN IF NOT EXISTS share_id TEXT")
                    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_notebooks_share_id ON notebooks(share_id)")
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS sources (
                            id TEXT PRIMARY KEY,
                            notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                            title TEXT NOT NULL,
                            source_type TEXT NOT NULL,
                            origin TEXT NOT NULL DEFAULT '',
                            char_count INTEGER NOT NULL DEFAULT 0,
                            chunk_count INTEGER NOT NULL DEFAULT 0,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS chunks (
                            id SERIAL PRIMARY KEY,
                            source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                            notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                            chunk_index INTEGER NOT NULL,
                            content TEXT NOT NULL,
                            embedding_json TEXT NOT NULL DEFAULT '[]'
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS messages (
                            id SERIAL PRIMARY KEY,
                            notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                            role TEXT NOT NULL,
                            content TEXT NOT NULL,
                            citations_json TEXT NOT NULL DEFAULT '[]',
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS notes (
                            id TEXT PRIMARY KEY,
                            notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                            title TEXT NOT NULL,
                            note_type TEXT NOT NULL DEFAULT 'note',
                            content TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS podcasts (
                            id TEXT PRIMARY KEY,
                            notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
                            title TEXT NOT NULL,
                            style TEXT NOT NULL DEFAULT 'deep_dive',
                            summary TEXT NOT NULL DEFAULT '',
                            dialogue_json TEXT NOT NULL DEFAULT '[]',
                            audio_b64 TEXT NOT NULL DEFAULT '',
                            duration_sec DOUBLE PRECISION NOT NULL DEFAULT 0,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                conn.commit()
            print("[DB] Connected to Cloud PostgreSQL (multi-tenant + sharing ready)")
            return
        except Exception as e:
            print(f"[DB WARN] PostgreSQL init failed ({type(e).__name__}: {e}). Falling back to SQLite.")
            USE_POSTGRES = False

    with _sqlite_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notebooks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                owner_id TEXT,
                share_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(notebooks)").fetchall()}
        if "owner_id" not in cols:
            conn.execute("ALTER TABLE notebooks ADD COLUMN owner_id TEXT")
        if "share_id" not in cols:
            conn.execute("ALTER TABLE notebooks ADD COLUMN share_id TEXT")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_notebooks_share_id ON notebooks(share_id)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL,
                origin TEXT NOT NULL DEFAULT '',
                char_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                notebook_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT NOT NULL DEFAULT '[]',
                FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE,
                FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                notebook_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL,
                title TEXT NOT NULL,
                note_type TEXT NOT NULL DEFAULT 'note',
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS podcasts (
                id TEXT PRIMARY KEY,
                notebook_id TEXT NOT NULL,
                title TEXT NOT NULL,
                style TEXT NOT NULL DEFAULT 'deep_dive',
                summary TEXT NOT NULL DEFAULT '',
                dialogue_json TEXT NOT NULL DEFAULT '[]',
                audio_b64 TEXT NOT NULL DEFAULT '',
                duration_sec REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()
    print("[DB] NotebookLM SQLite ready (notebooks.db - multi-tenant + sharing ready)")


# ==========================================
# USER ACCOUNTS
# ==========================================
def create_user(email: str, name: str, password_hash: str) -> dict:
    user_id = "usr_" + uuid.uuid4().hex[:12]
    clean_email = email.strip().lower()
    clean_name = (name.strip()[:60] or clean_email.split("@")[0])
    now = _now_iso()
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (id, email, name, password_hash, created_at)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (user_id, clean_email, clean_name, password_hash, now),
                )
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO users (id, email, name, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, clean_email, clean_name, password_hash, now),
            )
            conn.commit()
    return {"id": user_id, "email": clean_email, "name": clean_name, "created_at": now}


def get_user_by_email(email: str) -> dict | None:
    clean_email = email.strip().lower()
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, email, name, password_hash, created_at FROM users WHERE email = %s",
                    (clean_email,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    with _sqlite_conn() as conn:
        row = conn.execute(
            "SELECT id, email, name, password_hash, created_at FROM users WHERE email = ?",
            (clean_email,),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: str) -> dict | None:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, email, name, created_at FROM users WHERE id = %s",
                    (user_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    with _sqlite_conn() as conn:
        row = conn.execute(
            "SELECT id, email, name, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


# ==========================================
# NOTEBOOKS (PRIVATE + GUEST + SHAREABLE)
# ==========================================
def create_notebook(title: str = "Untitled Notebook", owner_id: str | None = None) -> dict:
    nb_id = "nb_" + uuid.uuid4().hex[:10]
    clean_title = (title.strip()[:80] or "Untitled Notebook")
    now = _now_iso()
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO notebooks (id, title, owner_id, share_id, created_at, updated_at) VALUES (%s, %s, %s, NULL, %s, %s)",
                    (nb_id, clean_title, owner_id, now, now),
                )
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                "INSERT INTO notebooks (id, title, owner_id, share_id, created_at, updated_at) VALUES (?, ?, ?, NULL, ?, ?)",
                (nb_id, clean_title, owner_id, now, now),
            )
            conn.commit()
    return {
        "id": nb_id,
        "title": clean_title,
        "owner_id": owner_id,
        "share_id": None,
        "created_at": now,
        "updated_at": now,
        "source_count": 0,
    }


def list_notebooks(owner_id: str | None = None) -> list[dict]:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                if owner_id:
                    cur.execute(
                        """
                        SELECT n.id, n.title, n.owner_id, n.share_id, n.created_at, n.updated_at,
                               (SELECT COUNT(*) FROM sources s WHERE s.notebook_id = n.id) AS source_count
                        FROM notebooks n
                        WHERE n.owner_id = %s
                        ORDER BY n.updated_at DESC
                        """,
                        (owner_id,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT n.id, n.title, n.owner_id, n.share_id, n.created_at, n.updated_at,
                               (SELECT COUNT(*) FROM sources s WHERE s.notebook_id = n.id) AS source_count
                        FROM notebooks n
                        WHERE n.owner_id IS NULL
                        ORDER BY n.updated_at DESC
                        """
                    )
                return [dict(r) for r in cur.fetchall()]

    with _sqlite_conn() as conn:
        if owner_id:
            rows = conn.execute(
                """
                SELECT n.id, n.title, n.owner_id, n.share_id, n.created_at, n.updated_at,
                       (SELECT COUNT(*) FROM sources s WHERE s.notebook_id = n.id) AS source_count
                FROM notebooks n
                WHERE n.owner_id = ?
                ORDER BY n.updated_at DESC
                """,
                (owner_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT n.id, n.title, n.owner_id, n.share_id, n.created_at, n.updated_at,
                       (SELECT COUNT(*) FROM sources s WHERE s.notebook_id = n.id) AS source_count
                FROM notebooks n
                WHERE n.owner_id IS NULL
                ORDER BY n.updated_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]


def _hydrate_notebook_children(notebook_row: dict) -> dict:
    notebook_id = notebook_row["id"]
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, notebook_id, title, source_type, origin, char_count, chunk_count, created_at
                    FROM sources WHERE notebook_id = %s ORDER BY created_at DESC
                    """,
                    (notebook_id,),
                )
                sources = [dict(r) for r in cur.fetchall()]
                cur.execute(
                    """
                    SELECT id, role, content, citations_json, created_at
                    FROM messages WHERE notebook_id = %s ORDER BY id ASC
                    """,
                    (notebook_id,),
                )
                msg_rows = [dict(r) for r in cur.fetchall()]
                cur.execute(
                    """
                    SELECT id, notebook_id, title, note_type, content, created_at
                    FROM notes WHERE notebook_id = %s ORDER BY created_at DESC
                    """,
                    (notebook_id,),
                )
                notes = [dict(r) for r in cur.fetchall()]
                cur.execute(
                    """
                    SELECT id, notebook_id, title, style, summary, dialogue_json,
                           CASE WHEN length(audio_b64) > 0 THEN 1 ELSE 0 END AS has_audio,
                           duration_sec, created_at
                    FROM podcasts WHERE notebook_id = %s ORDER BY created_at DESC
                    """,
                    (notebook_id,),
                )
                pod_rows = [dict(r) for r in cur.fetchall()]
    else:
        with _sqlite_conn() as conn:
            sources = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, notebook_id, title, source_type, origin, char_count, chunk_count, created_at
                    FROM sources WHERE notebook_id = ? ORDER BY created_at DESC
                    """,
                    (notebook_id,),
                ).fetchall()
            ]
            msg_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, role, content, citations_json, created_at
                    FROM messages WHERE notebook_id = ? ORDER BY id ASC
                    """,
                    (notebook_id,),
                ).fetchall()
            ]
            notes = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, notebook_id, title, note_type, content, created_at
                    FROM notes WHERE notebook_id = ? ORDER BY created_at DESC
                    """,
                    (notebook_id,),
                ).fetchall()
            ]
            pod_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT id, notebook_id, title, style, summary, dialogue_json,
                           CASE WHEN length(audio_b64) > 0 THEN 1 ELSE 0 END AS has_audio,
                           duration_sec, created_at
                    FROM podcasts WHERE notebook_id = ? ORDER BY created_at DESC
                    """,
                    (notebook_id,),
                ).fetchall()
            ]

    messages = [
        {
            "id": r["id"],
            "role": r["role"],
            "content": r["content"],
            "citations": json.loads(r["citations_json"] or "[]"),
            "created_at": r["created_at"],
        }
        for r in msg_rows
    ]
    podcasts = [
        {
            "id": r["id"],
            "notebook_id": r["notebook_id"],
            "title": r["title"],
            "style": r["style"],
            "summary": r["summary"],
            "dialogue": json.loads(r["dialogue_json"] or "[]"),
            "has_audio": bool(r["has_audio"]),
            "duration_sec": r["duration_sec"],
            "created_at": r["created_at"],
        }
        for r in pod_rows
    ]

    result = dict(notebook_row)
    result["sources"] = sources
    result["messages"] = messages
    result["notes"] = notes
    result["podcasts"] = podcasts
    return result


def get_notebook(notebook_id: str, owner_id: str | None = None) -> dict | None:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                if owner_id:
                    cur.execute(
                        "SELECT id, title, owner_id, share_id, created_at, updated_at FROM notebooks WHERE id = %s AND owner_id = %s",
                        (notebook_id, owner_id),
                    )
                else:
                    cur.execute(
                        "SELECT id, title, owner_id, share_id, created_at, updated_at FROM notebooks WHERE id = %s AND owner_id IS NULL",
                        (notebook_id,),
                    )
                nb = cur.fetchone()
    else:
        with _sqlite_conn() as conn:
            if owner_id:
                nb = conn.execute(
                    "SELECT id, title, owner_id, share_id, created_at, updated_at FROM notebooks WHERE id = ? AND owner_id = ?",
                    (notebook_id, owner_id),
                ).fetchone()
            else:
                nb = conn.execute(
                    "SELECT id, title, owner_id, share_id, created_at, updated_at FROM notebooks WHERE id = ? AND owner_id IS NULL",
                    (notebook_id,),
                ).fetchone()

    if not nb:
        return None
    return _hydrate_notebook_children(dict(nb))


def set_notebook_share(notebook_id: str, owner_id: str | None, enabled: bool) -> str | None:
    existing = get_notebook(notebook_id, owner_id)
    if not existing:
        return None

    new_share_id = (existing.get("share_id") or ("shr_" + uuid.uuid4().hex[:12])) if enabled else None
    now = _now_iso()
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE notebooks SET share_id = %s, updated_at = %s WHERE id = %s",
                    (new_share_id, now, notebook_id),
                )
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                "UPDATE notebooks SET share_id = ?, updated_at = ? WHERE id = ?",
                (new_share_id, now, notebook_id),
            )
            conn.commit()
    return new_share_id


def get_shared_notebook(share_id: str) -> dict | None:
    if not share_id:
        return None
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT n.id, n.title, n.owner_id, n.share_id, n.created_at, n.updated_at,
                           u.name AS owner_name
                    FROM notebooks n
                    LEFT JOIN users u ON u.id = n.owner_id
                    WHERE n.share_id = %s
                    """,
                    (share_id,),
                )
                nb = cur.fetchone()
    else:
        with _sqlite_conn() as conn:
            nb = conn.execute(
                """
                SELECT n.id, n.title, n.owner_id, n.share_id, n.created_at, n.updated_at,
                       u.name AS owner_name
                FROM notebooks n
                LEFT JOIN users u ON u.id = n.owner_id
                WHERE n.share_id = ?
                """,
                (share_id,),
            ).fetchone()

    if not nb:
        return None
    hydrated = _hydrate_notebook_children(dict(nb))
    hydrated["read_only"] = True
    hydrated["owner_name"] = hydrated.get("owner_name") or "Guest"
    return hydrated


def delete_notebook(notebook_id: str, owner_id: str | None = None) -> bool:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                if owner_id:
                    cur.execute("DELETE FROM notebooks WHERE id = %s AND owner_id = %s", (notebook_id, owner_id))
                else:
                    cur.execute("DELETE FROM notebooks WHERE id = %s AND owner_id IS NULL", (notebook_id,))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted

    with _sqlite_conn() as conn:
        if owner_id:
            cur = conn.execute("DELETE FROM notebooks WHERE id = ? AND owner_id = ?", (notebook_id, owner_id))
        else:
            cur = conn.execute("DELETE FROM notebooks WHERE id = ? AND owner_id IS NULL", (notebook_id,))
        conn.commit()
        return cur.rowcount > 0


def add_source_with_chunks(
    notebook_id: str,
    title: str,
    source_type: str,
    origin: str,
    char_count: int,
    chunks: list[str],
    embeddings: list[list[float]],
) -> dict:
    src_id = "src_" + uuid.uuid4().hex[:10]
    now = _now_iso()
    clean_title = (title.strip()[:120] or "Untitled Source")

    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO sources (id, notebook_id, title, source_type, origin, char_count, chunk_count, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (src_id, notebook_id, clean_title, source_type, origin, char_count, len(chunks), now),
                )
                for idx, (text, vec) in enumerate(zip(chunks, embeddings)):
                    cur.execute(
                        """
                        INSERT INTO chunks (source_id, notebook_id, chunk_index, content, embedding_json)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (src_id, notebook_id, idx, text, json.dumps(vec or [])),
                    )
                cur.execute("UPDATE notebooks SET updated_at = %s WHERE id = %s", (now, notebook_id))
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO sources (id, notebook_id, title, source_type, origin, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (src_id, notebook_id, clean_title, source_type, origin, char_count, len(chunks), now),
            )
            for idx, (text, vec) in enumerate(zip(chunks, embeddings)):
                conn.execute(
                    """
                    INSERT INTO chunks (source_id, notebook_id, chunk_index, content, embedding_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (src_id, notebook_id, idx, text, json.dumps(vec or [])),
                )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            conn.commit()

    return {
        "id": src_id,
        "notebook_id": notebook_id,
        "title": clean_title,
        "source_type": source_type,
        "origin": origin,
        "char_count": char_count,
        "chunk_count": len(chunks),
        "created_at": now,
    }


def delete_source(notebook_id: str, source_id: str) -> bool:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM sources WHERE id = %s AND notebook_id = %s", (source_id, notebook_id))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted

    with _sqlite_conn() as conn:
        cur = conn.execute("DELETE FROM sources WHERE id = ? AND notebook_id = ?", (source_id, notebook_id))
        conn.commit()
        return cur.rowcount > 0


def get_chunks_for_sources(notebook_id: str, source_ids: list[str] | None = None) -> list[dict]:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                if source_ids:
                    placeholders = ",".join("%s" for _ in source_ids)
                    cur.execute(
                        f"""
                        SELECT c.id, c.source_id, c.chunk_index, c.content, c.embedding_json,
                               s.title AS source_title, s.source_type, s.origin
                        FROM chunks c
                        JOIN sources s ON s.id = c.source_id
                        WHERE c.notebook_id = %s AND c.source_id IN ({placeholders})
                        ORDER BY c.source_id, c.chunk_index
                        """,
                        tuple([notebook_id, *source_ids]),
                    )
                else:
                    cur.execute(
                        """
                        SELECT c.id, c.source_id, c.chunk_index, c.content, c.embedding_json,
                               s.title AS source_title, s.source_type, s.origin
                        FROM chunks c
                        JOIN sources s ON s.id = c.source_id
                        WHERE c.notebook_id = %s
                        ORDER BY c.source_id, c.chunk_index
                        """,
                        (notebook_id,),
                    )
                rows = [dict(r) for r in cur.fetchall()]
    else:
        with _sqlite_conn() as conn:
            if source_ids:
                placeholders = ",".join("?" for _ in source_ids)
                rows = [
                    dict(r)
                    for r in conn.execute(
                        f"""
                        SELECT c.id, c.source_id, c.chunk_index, c.content, c.embedding_json,
                               s.title AS source_title, s.source_type, s.origin
                        FROM chunks c
                        JOIN sources s ON s.id = c.source_id
                        WHERE c.notebook_id = ? AND c.source_id IN ({placeholders})
                        ORDER BY c.source_id, c.chunk_index
                        """,
                        [notebook_id, *source_ids],
                    ).fetchall()
                ]
            else:
                rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT c.id, c.source_id, c.chunk_index, c.content, c.embedding_json,
                               s.title AS source_title, s.source_type, s.origin
                        FROM chunks c
                        JOIN sources s ON s.id = c.source_id
                        WHERE c.notebook_id = ?
                        ORDER BY c.source_id, c.chunk_index
                        """,
                        (notebook_id,),
                    ).fetchall()
                ]

    return [
        {
            "id": r["id"],
            "source_id": r["source_id"],
            "source_title": r["source_title"],
            "source_type": r["source_type"],
            "origin": r["origin"],
            "chunk_index": r["chunk_index"],
            "content": r["content"],
            "embedding": json.loads(r["embedding_json"] or "[]"),
        }
        for r in rows
    ]


def save_message(notebook_id: str, role: str, content: str, citations: list[dict] | None = None) -> None:
    now = _now_iso()
    citations_str = json.dumps(citations or [])
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO messages (notebook_id, role, content, citations_json, created_at)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (notebook_id, role, content, citations_str, now),
                )
                cur.execute("UPDATE notebooks SET updated_at = %s WHERE id = %s", (now, notebook_id))
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO messages (notebook_id, role, content, citations_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (notebook_id, role, content, citations_str, now),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            conn.commit()


def clear_messages(notebook_id: str) -> None:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM messages WHERE notebook_id = %s", (notebook_id,))
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute("DELETE FROM messages WHERE notebook_id = ?", (notebook_id,))
            conn.commit()


def create_note(notebook_id: str, title: str, note_type: str, content: str) -> dict:
    note_id = "note_" + uuid.uuid4().hex[:10]
    clean_title = (title.strip()[:120] or "Untitled Note")
    now = _now_iso()
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO notes (id, notebook_id, title, note_type, content, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (note_id, notebook_id, clean_title, note_type, content, now),
                )
                cur.execute("UPDATE notebooks SET updated_at = %s WHERE id = %s", (now, notebook_id))
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO notes (id, notebook_id, title, note_type, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (note_id, notebook_id, clean_title, note_type, content, now),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            conn.commit()
    return {
        "id": note_id,
        "notebook_id": notebook_id,
        "title": clean_title,
        "note_type": note_type,
        "content": content,
        "created_at": now,
    }


def delete_note(notebook_id: str, note_id: str) -> bool:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM notes WHERE id = %s AND notebook_id = %s", (note_id, notebook_id))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted

    with _sqlite_conn() as conn:
        cur = conn.execute("DELETE FROM notes WHERE id = ? AND notebook_id = ?", (note_id, notebook_id))
        conn.commit()
        return cur.rowcount > 0


def create_podcast(
    notebook_id: str,
    title: str,
    style: str,
    summary: str,
    dialogue: list[dict],
    audio_bytes: bytes,
    duration_sec: float,
) -> dict:
    pod_id = "pod_" + uuid.uuid4().hex[:10]
    clean_title = (title.strip()[:120] or "Audio Overview")
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii") if audio_bytes else ""
    dialogue_str = json.dumps(dialogue)
    now = _now_iso()

    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO podcasts (id, notebook_id, title, style, summary, dialogue_json, audio_b64, duration_sec, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (pod_id, notebook_id, clean_title, style, summary, dialogue_str, audio_b64, duration_sec, now),
                )
                cur.execute("UPDATE notebooks SET updated_at = %s WHERE id = %s", (now, notebook_id))
            conn.commit()
    else:
        with _sqlite_conn() as conn:
            conn.execute(
                """
                INSERT INTO podcasts (id, notebook_id, title, style, summary, dialogue_json, audio_b64, duration_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pod_id, notebook_id, clean_title, style, summary, dialogue_str, audio_b64, duration_sec, now),
            )
            conn.execute("UPDATE notebooks SET updated_at = ? WHERE id = ?", (now, notebook_id))
            conn.commit()

    return {
        "id": pod_id,
        "notebook_id": notebook_id,
        "title": clean_title,
        "style": style,
        "summary": summary,
        "dialogue": dialogue,
        "has_audio": bool(audio_bytes),
        "duration_sec": duration_sec,
        "created_at": now,
    }


def get_podcast_audio(notebook_id: str, podcast_id: str, owner_id: str | None = None) -> tuple[str, bytes] | None:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                if owner_id:
                    cur.execute(
                        """
                        SELECT p.title, p.audio_b64
                        FROM podcasts p
                        JOIN notebooks n ON n.id = p.notebook_id
                        WHERE p.id = %s AND p.notebook_id = %s AND n.owner_id = %s
                        """,
                        (podcast_id, notebook_id, owner_id),
                    )
                else:
                    cur.execute(
                        """
                        SELECT p.title, p.audio_b64
                        FROM podcasts p
                        JOIN notebooks n ON n.id = p.notebook_id
                        WHERE p.id = %s AND p.notebook_id = %s AND n.owner_id IS NULL
                        """,
                        (podcast_id, notebook_id),
                    )
                row = cur.fetchone()
    else:
        with _sqlite_conn() as conn:
            if owner_id:
                row = conn.execute(
                    """
                    SELECT p.title, p.audio_b64
                    FROM podcasts p
                    JOIN notebooks n ON n.id = p.notebook_id
                    WHERE p.id = ? AND p.notebook_id = ? AND n.owner_id = ?
                    """,
                    (podcast_id, notebook_id, owner_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT p.title, p.audio_b64
                    FROM podcasts p
                    JOIN notebooks n ON n.id = p.notebook_id
                    WHERE p.id = ? AND p.notebook_id = ? AND n.owner_id IS NULL
                    """,
                    (podcast_id, notebook_id),
                ).fetchone()

    if not row or not row["audio_b64"]:
        return None
    return row["title"], base64.b64decode(row["audio_b64"].encode("ascii"))


def get_shared_podcast_audio(share_id: str, podcast_id: str) -> tuple[str, bytes] | None:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT p.title, p.audio_b64
                    FROM podcasts p
                    JOIN notebooks n ON n.id = p.notebook_id
                    WHERE p.id = %s AND n.share_id = %s
                    """,
                    (podcast_id, share_id),
                )
                row = cur.fetchone()
    else:
        with _sqlite_conn() as conn:
            row = conn.execute(
                """
                SELECT p.title, p.audio_b64
                FROM podcasts p
                JOIN notebooks n ON n.id = p.notebook_id
                WHERE p.id = ? AND n.share_id = ?
                """,
                (podcast_id, share_id),
            ).fetchone()

    if not row or not row["audio_b64"]:
        return None
    return row["title"], base64.b64decode(row["audio_b64"].encode("ascii"))


def delete_podcast(notebook_id: str, podcast_id: str) -> bool:
    if USE_POSTGRES:
        with _pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM podcasts WHERE id = %s AND notebook_id = %s", (podcast_id, notebook_id))
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted

    with _sqlite_conn() as conn:
        cur = conn.execute("DELETE FROM podcasts WHERE id = ? AND notebook_id = ?", (podcast_id, notebook_id))
        conn.commit()
        return cur.rowcount > 0
