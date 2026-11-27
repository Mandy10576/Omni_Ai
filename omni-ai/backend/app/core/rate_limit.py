from fastapi import Depends, HTTPException, status

from app.core.config import get_settings
from app.core.security import get_current_user
from app.models.user import User
from app.services.cache import get_cache


def rate_limit(user: User = Depends(get_current_user)) -> User:
    """Fixed-window limiter: N requests / minute / user (Redis counter or memory)."""
    limit = get_settings().rate_limit_per_minute
    n = get_cache().incr(f"rl:{user.id}", ttl=60)
    if n > limit:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, f"Rate limit exceeded ({limit}/min)")
    return user
