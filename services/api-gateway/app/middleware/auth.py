import secrets

from fastapi import Header, HTTPException, status

from app.config import settings


async def verify_api_key(authorization: str | None = Header(default=None)) -> None:
    if not authorization:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authorization header missing")

    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Authorization header must be 'Bearer <key>'"
        )

    token = authorization.removeprefix("Bearer ").strip()
    # compare_digest takes the same time whether or not the prefix matches,
    # so response timing does not reveal how much of a key was right.
    if not any(secrets.compare_digest(token, key) for key in settings.API_KEYS):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key")
