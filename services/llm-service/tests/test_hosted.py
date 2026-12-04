import httpx
import httpx2
import pytest
from conftest import claude_message, openai_response
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services.pricing import cost_usd, daily_spend

HARD = "Explain step by step why HNSW trades recall for speed, and compare it with IVF."
client = TestClient(app)


@pytest.fixture
def claude_large(monkeypatch, claude, ollama):
    monkeypatch.setattr(settings, "LARGE_MODEL", "claude-haiku-5-5")
    return claude


def generate(prompt=HARD, headers=None, **extra):
    return client.post(
        "/generate", json={"prompt": prompt, "max_new_tokens": 200, **extra}, headers=headers
    )


def test_hard_prompt_goes_to_claude_with_cost(claude_large):
    response = generate()

    body = response.json()
    assert response.status_code == 200, body
    assert body["model_name"] == "claude-haiku-5-5"
    assert body["provider"] == "anthropic"
    assert body["generated_text"] == "Paris."
    assert body["routing"]["decision"] == "routed_large"
    assert body["cost_usd"] == pytest.approx((12 * 0.10 + 30 * 0.50) / 1_000_000)


def test_claude_request_leaves_room_for_thinking_and_sends_no_sampling(claude_large):
    generate()

    sent = claude_large.requests[-1]
    assert sent["max_tokens"] == 200 + settings.HOSTED_THINKING_HEADROOM_TOKENS
    assert sent["output_config"] == {"effort": "low"}
    assert "temperature" not in sent
    assert "fallbacks" not in sent  # Haiku 5.5 has no server-side fallback


def test_easy_prompt_stays_local_and_free(claude_large):
    body = generate("What is the capital of France?").json()

    assert body["provider"] == "ollama"
    assert body["cost_usd"] == 0.0
    assert claude_large.requests == []


@pytest.mark.parametrize(
    "message, reason",
    [
        (claude_message(text="", stop_reason="max_tokens"), "returned no answer"),
        (claude_message(text="", stop_reason="refusal",
                        stop_details={"type": "refusal", "category": "cyber", "explanation": "x"}),
         "declined the request"),
    ],
)
def test_empty_or_refused_answer_falls_back_to_local(claude_large, message, reason):
    claude_large.handler = lambda request: httpx2.Response(200, json=message)

    body = generate().json()

    assert body["provider"] == "ollama"
    assert body["routing"]["fallback_used"] is True
    assert reason in body["routing"]["fallback_reason"]


def test_missing_key_falls_back_without_calling_the_api(claude_large, monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")

    body = generate().json()

    assert body["provider"] == "ollama"
    assert body["routing"]["fallback_reason"] == "No Anthropic API key: add yours in the UI or set ANTHROPIC_API_KEY."
    assert claude_large.requests == []


def test_explicit_hosted_model_without_key_is_a_clear_502(ollama):
    response = generate(model="claude-haiku-5-5")

    assert response.status_code == 502
    assert response.json()["detail"] == "No Anthropic API key: add yours in the UI or set ANTHROPIC_API_KEY."


def test_rejected_key_message_does_not_leak_the_key(claude_large):
    claude_large.handler = lambda request: httpx2.Response(
        401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key test-key"}}
    )

    body = generate().json()

    assert body["routing"]["fallback_reason"] == "ANTHROPIC_API_KEY was rejected."


def test_hosted_timeout_is_504_without_fallback(claude_large, ollama):
    def handler(request):
        raise httpx2.ReadTimeout("slow", request=request)

    claude_large.handler = handler
    response = generate()

    assert response.status_code == 504
    assert "claude-haiku-5-5 timed out" in response.json()["detail"]
    assert ollama.requests == []


def test_daily_budget_sends_hard_prompts_local_once_spent(claude_large, monkeypatch):
    monkeypatch.setattr(settings, "HOSTED_DAILY_BUDGET_USD", 0.00001)  # below one call

    first = generate().json()
    second = generate().json()

    assert first["provider"] == "anthropic"
    assert daily_spend.total == pytest.approx(first["cost_usd"])
    assert second["provider"] == "ollama"
    assert "daily budget" in second["routing"]["fallback_reason"]


def test_openai_model_via_responses_api(gpt, ollama, monkeypatch):
    monkeypatch.setattr(settings, "LARGE_MODEL", "gpt-5.5")

    body = generate().json()

    sent = gpt.requests[-1]
    assert body["provider"] == "openai"
    assert body["generated_text"] == "Paris."
    assert body["cost_usd"] is None  # no built-in price for this model
    assert sent["max_output_tokens"] == 200 + settings.HOSTED_THINKING_HEADROOM_TOKENS
    assert sent["reasoning"] == {"effort": "low"}
    assert "temperature" not in sent


def test_openai_incomplete_answer_falls_back(gpt, ollama, monkeypatch):
    monkeypatch.setattr(settings, "LARGE_MODEL", "gpt-5.5")
    gpt.handler = lambda request: httpx2.Response(200, json=openai_response(text="", status="incomplete"))

    body = generate().json()

    assert body["provider"] == "ollama"
    assert "status: incomplete" in body["routing"]["fallback_reason"]


def test_model_prices_override_adds_a_price(monkeypatch):
    monkeypatch.setattr(settings, "MODEL_PRICES", '{"gpt-5.5": [1.0, 8.0]}')

    assert cost_usd("gpt-5.5", 1_000_000, 1_000_000, hosted=True) == 9.0


def test_long_prompts_use_the_higher_haiku_rate_card():
    assert cost_usd("claude-haiku-5-5", 100_001, 0, hosted=True) == pytest.approx(100_001 * 0.50 / 1e6)
    assert cost_usd("claude-haiku-5-5", 100_000, 0, hosted=True) == pytest.approx(100_000 * 0.10 / 1e6)


def test_readiness_reports_hosted_tier_without_requiring_it(claude_large, ollama):
    ollama.handler = lambda request: httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})

    body = client.get("/ready").json()

    assert body["status"] == "ok"
    assert body["missing_models"] == []
    assert body["hosted_models"] == {"claude-haiku-5-5": True}


def test_callers_own_key_is_used_and_not_billed_to_the_server(claude_large, monkeypatch):
    monkeypatch.setattr(settings, "HOSTED_DAILY_BUDGET_USD", 0.00001)

    first = generate(headers={"X-Anthropic-Api-Key": "sk-ant-user"}).json()
    second = generate(headers={"X-Anthropic-Api-Key": "sk-ant-user"}).json()

    assert claude_large.keys == ["sk-ant-user", "sk-ant-user"]
    assert first["key_source"] == second["key_source"] == "user"
    assert second["provider"] == "anthropic", "the server's budget cap must not block user keys"
    assert daily_spend.total == 0


def test_callers_key_works_when_the_server_has_none(claude_large, monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "")

    body = generate(headers={"X-Anthropic-Api-Key": "sk-ant-user"}).json()

    assert body["provider"] == "anthropic"
    assert body["key_source"] == "user"


def test_rejected_user_key_names_the_user_key(claude_large):
    claude_large.handler = lambda request: httpx2.Response(
        401, json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    )

    body = generate(headers={"X-Anthropic-Api-Key": "sk-ant-bad"}).json()

    assert body["provider"] == "ollama"
    assert body["routing"]["fallback_reason"] == "Your Anthropic API key was rejected."


def test_server_key_is_used_when_the_caller_sends_none(claude_large):
    body = generate().json()

    assert claude_large.keys == ["test-key"]
    assert body["key_source"] == "server"


def test_openai_key_header_reaches_openai(gpt, ollama, monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "")

    body = generate(model="gpt-5.5", headers={"X-OpenAI-Api-Key": "sk-user"}).json()

    assert gpt.keys == ["sk-user"]
    assert body["key_source"] == "user"


def test_dated_model_ids_match_their_price_but_not_a_shorter_name(monkeypatch):
    monkeypatch.setattr(settings, "MODEL_PRICES", '{"gpt-5": [1.0, 1.0], "gpt-5.5": [2.0, 2.0]}')

    assert cost_usd("gpt-5.5-2026-08-01", 1_000_000, 0, hosted=True) == 2.0
    assert cost_usd("gpt-5.55", 1_000_000, 0, hosted=True) is None


def test_model_list_marks_hosted_models_usable_per_key(ollama, monkeypatch):
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "server-key")

    anonymous = {m["id"]: m for m in client.get("/models").json()["models"]}
    with_key = {
        m["id"]: m
        for m in client.get("/models", headers={"X-OpenAI-Api-Key": "sk-user"}).json()["models"]
    }

    assert anonymous["llama3.2:3b"] == {"id": "llama3.2:3b", "provider": "ollama", "tier": "small", "usable": True}
    assert anonymous["claude-haiku-5-5"]["usable"] is True
    assert anonymous["gpt-5.5"]["usable"] is False
    assert with_key["gpt-5.5"]["usable"] is True
