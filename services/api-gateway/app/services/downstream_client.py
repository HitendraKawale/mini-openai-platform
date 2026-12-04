import logging

import httpx
from fastapi import HTTPException, status

from app.config import settings

logger = logging.getLogger(__name__)

# Downstream errors whose `detail` was written for end users and is safe to
# pass through, e.g. "Only .txt and .md files are supported." (400) or
# "Generation timed out after 120s..." (504). Anything else becomes a
# generic 502 so stack traces and HTML error pages never reach clients.
PASSTHROUGH_STATUSES = {400, 413, 502, 503, 504}


async def call(
    method: str,
    url: str,
    service: str,
    request_id: str,
    json: dict | None = None,
    files: dict | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    """Call an internal service, translating failures into HTTPExceptions."""
    headers = {"X-Request-ID": request_id, **(extra_headers or {})}
    try:
        async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT_SECONDS) as client:
            response = await client.request(method, url, json=json, files=files, headers=headers)
            response.raise_for_status()
            return response.json()
    except httpx.HTTPError as exc:
        logger.warning(
            "downstream_call_failed",
            exc_info=True,
            extra={"service": service, "request_id": request_id},
        )
        raise downstream_error(exc, service) from exc


async def post(url: str, service: str, request_id: str, **kwargs) -> dict:
    return await call("POST", url, service, request_id, **kwargs)


async def get(url: str, service: str, request_id: str, **kwargs) -> dict:
    return await call("GET", url, service, request_id, **kwargs)


def downstream_error(exc: httpx.HTTPError, service: str) -> HTTPException:
    if isinstance(exc, httpx.TimeoutException):
        return HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, f"{service} timed out.")

    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = None
        if code in PASSTHROUGH_STATUSES and isinstance(detail, str):
            return HTTPException(code, detail)
        return HTTPException(status.HTTP_502_BAD_GATEWAY, f"{service} returned HTTP {code}.")

    return HTTPException(status.HTTP_502_BAD_GATEWAY, f"{service} is unavailable.")
