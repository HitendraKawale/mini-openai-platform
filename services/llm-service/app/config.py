import os


class Settings:
    APP_NAME: str = "llm-service"
    APP_VERSION: str = "0.1.0"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    # Ollama otherwise allocates the model's full context window. Phi-3's is
    # 128k tokens, which reserved ~48 GiB of KV cache on a 16 GB machine.
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
    REQUEST_TIMEOUT_SECONDS: float = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))
    READINESS_TIMEOUT_SECONDS: float = 2.0

    # Each tier is a model name; claude-* and gpt-* names are served by the
    # hosted APIs, anything else by Ollama.
    ROUTING_ENABLED: bool = os.getenv("ROUTING_ENABLED", "true").lower() == "true"
    SMALL_MODEL: str = os.getenv("SMALL_MODEL", "llama3.2:3b")
    LARGE_MODEL: str = os.getenv("LARGE_MODEL", "phi3:latest")
    ROUTING_THRESHOLD: float = float(os.getenv("ROUTING_THRESHOLD", "0.3"))

    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    HOSTED_TIMEOUT_SECONDS: float = float(os.getenv("HOSTED_TIMEOUT_SECONDS", "60"))
    # Hosted reasoning models spend part of max_tokens thinking before they
    # answer; this much is added on top of the requested answer length.
    HOSTED_THINKING_HEADROOM_TOKENS: int = int(os.getenv("HOSTED_THINKING_HEADROOM_TOKENS", "1024"))
    HOSTED_EFFORT: str = os.getenv("HOSTED_EFFORT", "low")
    # 0 disables the cap. Once reached, hosted tiers fall back to local.
    HOSTED_DAILY_BUDGET_USD: float = float(os.getenv("HOSTED_DAILY_BUDGET_USD", "0"))
    MODEL_PRICES: str = os.getenv("MODEL_PRICES", "")
    # Hosted models offered in the model picker, besides the two tiers.
    HOSTED_MODELS: list[str] = [
        m.strip() for m in os.getenv("HOSTED_MODELS", "claude-haiku-5-5,gpt-5.5").split(",") if m.strip()
    ]


settings = Settings()
