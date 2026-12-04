import time

from fastapi import APIRouter, Depends, Request

from app.config import settings
from app.middleware.auth import verify_api_key
from app.models.chat import ChatCompletionRequest, Message
from app.services.cache import gateway_cache
from app.services.downstream_client import post
from app.services.provider_keys import provider_keys

router = APIRouter(prefix="/v1/chat", tags=["chat"])


def to_prompt(messages: list[Message]) -> str:
    """Flatten an OpenAI-style message list into one prompt for /api/generate."""
    if len(messages) == 1:
        return messages[0].content
    turns = "\n\n".join(f"{m.role.capitalize()}: {m.content}" for m in messages)
    return f"{turns}\n\nAssistant:"


@router.post("/completions", dependencies=[Depends(verify_api_key)])
async def chat_completions(payload: ChatCompletionRequest, request: Request):
    keys = provider_keys(request)
    downstream_payload = {
        "prompt": to_prompt(payload.messages),
        "max_new_tokens": payload.max_tokens,
        "temperature": payload.temperature,
        "model": payload.model,
    }

    # Only deterministic requests are cached: replaying one sampled answer
    # for every temperature > 0 request would hide that answers vary.
    cacheable = settings.CACHE_ENABLED and payload.temperature == 0
    # Which providers the caller brought keys for changes routing, so it is part
    # of the key. The key values never are.
    cache_key = gateway_cache.make_key(
        "chat", {**downstream_payload, "key_providers": sorted(keys)}
    )
    if cacheable and (cached := gateway_cache.get(cache_key)) is not None:
        return cached

    result = await post(
        f"{settings.LLM_SERVICE_URL}/generate",
        service="LLM service",
        request_id=request.state.request_id,
        json=downstream_payload,
        extra_headers=keys,
    )

    usage = result["usage"]
    response_payload = {
        "id": f"chatcmpl-{request.state.request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result["model_name"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result["generated_text"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "total_tokens": usage["total_tokens"],
        },
        # Not part of the OpenAI schema: why this model served the request,
        # what it cost, and whose key paid ("user", "server", or null if local).
        "routing": result.get("routing"),
        "cost_usd": result.get("cost_usd"),
        "key_source": result.get("key_source"),
    }

    if cacheable:
        gateway_cache.set(cache_key, response_payload, settings.CACHE_TTL_SECONDS)
    return response_payload
