from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import create_access_token, get_current_user, hash_password, verify_password
from app.database.db import get_db
from app.models.user import User
from app.schemas.auth import RegisterRequest, TokenResponse, UserOut
from app.services.cache import get_cache

router = APIRouter(prefix="/auth", tags=["auth"])


def _out(u: User) -> UserOut:
    return UserOut(id=u.id, username=u.username, role=u.role)


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: RegisterRequest, db: Session = Depends(get_db)) -> UserOut:
    if db.scalar(select(User).where(User.username == body.username.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT, "Username already taken")
    is_first = (db.scalar(select(func.count()).select_from(User)) or 0) == 0
    user = User(
        username=body.username.lower(),
        password_hash=hash_password(body.password),
        role="admin" if is_first else "user",  # first account becomes admin
    )
    db.add(user)
    db.commit()
    return _out(user)


@router.post("/login", response_model=TokenResponse)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)) -> TokenResponse:
    username = form.username.lower()
    # brute-force protection: max 10 attempts / minute / username
    if get_cache().incr(f"login:{username}", ttl=60) > 10:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many login attempts. Wait a minute.")
    user = db.scalar(select(User).where(User.username == username))
    if not user or not verify_password(form.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong username or password")
    return TokenResponse(access_token=create_access_token(user), user=_out(user))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> UserOut:
    return _out(user)
