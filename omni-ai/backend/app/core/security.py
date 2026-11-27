import hashlib
import hmac
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.db import get_db
from app.models.user import User

log = logging.getLogger("omniai.security")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

_runtime_secret: str | None = None


def _secret() -> str:
    """JWT signing key from env. If missing we generate a per-process one (dev only)."""
    global _runtime_secret
    s = get_settings().jwt_secret
    if s:
        return s
    if _runtime_secret is None:
        _runtime_secret = secrets.token_hex(32)
        log.warning("JWT_SECRET not set - using a temporary key; logins reset on restart.")
    return _runtime_secret


# ---------- passwords (PBKDF2-HMAC-SHA256, salted) ----------
_ITERATIONS = 200_000


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)
    return f"{salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, hash_hex = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), _ITERATIONS)
        return hmac.compare_digest(dk.hex(), hash_hex)  # constant-time compare
    except ValueError:
        return False


# ---------- JWT ----------
def create_access_token(user: User) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=get_settings().jwt_expire_minutes)
    payload = {"sub": str(user.id), "role": user.role, "exp": exp}
    return jwt.encode(payload, _secret(), algorithm="HS256")


def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    err = HTTPException(
        status.HTTP_401_UNAUTHORIZED, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"}
    )
    try:
        payload = jwt.decode(token, _secret(), algorithms=["HS256"])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise err
    user = db.get(User, user_id)
    if user is None:
        raise err
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    """Authorization (not just authentication): only admins pass."""
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin only")
    return user
