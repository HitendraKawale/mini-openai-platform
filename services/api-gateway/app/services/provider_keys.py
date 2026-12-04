import re

from fastapi import HTTPException, Request, status

# Headers that carry a caller's own Anthropic / OpenAI key. The gateway passes
# them to rag-service and llm-service for that request only; nothing stores,
# logs or caches them.
KEY_HEADERS = ("x-anthropic-api-key", "x-openai-api-key")
_KEY_FORMAT = re.compile(r"^[A-Za-z0-9_\-.]{1,256}$")


def provider_keys(request: Request) -> dict[str, str]:
    keys = {}
    for header in KEY_HEADERS:
        value = request.headers.get(header, "").strip()
        if not value:
            continue
        if not _KEY_FORMAT.match(value):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"{header} is malformed: expected up to 256 letters, digits, '-', '_' or '.'.",
            )
        keys[header] = value
    return keys
