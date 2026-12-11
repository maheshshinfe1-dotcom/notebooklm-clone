import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
import jwt

JWT_ALGORITHM = "HS256"
TOKEN_EXPIRE_DAYS = 7


def _load_jwt_secret() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == "JWT_SECRET":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val

    val = (os.getenv("JWT_SECRET") or "").strip().strip('"').strip("'")
    if val:
        return val

    print("[AUTH WARN] JWT_SECRET not set. Using temporary local dev secret. Set JWT_SECRET in Render Environment!")
    return "local-dev-notebooklm-secret-change-in-production"


JWT_SECRET = _load_jwt_secret()


def hash_password(password: str) -> str:
    """Hashes a plaintext password with a unique 16-byte random salt using scrypt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verifies a plaintext password against a stored scrypt hash in constant time."""
    try:
        scheme, salt_hex, hash_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_access_token(user_id: str, email: str, name: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "name": name,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(days=TOKEN_EXPIRE_DAYS)).timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict | None:
    if not token:
        return None
    try:
        return jwt.decode(token.strip(), JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except Exception:
        return None


def extract_bearer_token(auth_header: str | None) -> str:
    if not auth_header:
        return ""
    parts = auth_header.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""
