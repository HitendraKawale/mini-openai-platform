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

    ROUTING_ENABLED: bool = os.getenv("ROUTING_ENABLED", "true").lower() == "true"
    OLLAMA_SMALL_MODEL: str = os.getenv("OLLAMA_SMALL_MODEL", "llama3.2:3b")
    OLLAMA_LARGE_MODEL: str = os.getenv("OLLAMA_LARGE_MODEL", "phi3:latest")
    ROUTING_THRESHOLD: float = float(os.getenv("ROUTING_THRESHOLD", "0.3"))


settings = Settings()
