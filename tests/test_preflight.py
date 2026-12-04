import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "preflight.sh"
BOTH = ["llama3.2:3b", "phi3:latest"]


def run_preflight(tmp_path, docker_ok=True, ollama_ok=True, models=BOTH, busy_port=False):
    """Run preflight.sh with docker, curl and lsof replaced by stubs."""
    tags = json.dumps({"models": [{"name": m} for m in models]}, separators=(",", ":"))
    stubs = {
        "docker": "exit 0" if docker_ok else "exit 1",
        "curl": f"printf '%s' '{tags}'" if ollama_ok else "exit 7",
        "lsof": "exit 0" if busy_port else "exit 1",
    }
    for name, body in stubs.items():
        path = tmp_path / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"docker_ok": False}, "Start Docker Desktop"),
        ({"ollama_ok": False}, "ollama serve"),
        ({"models": ["phi3:latest"]}, "ollama pull llama3.2:3b"),
        ({"models": ["llama3.2:3b"]}, "ollama pull phi3:latest"),
        ({"busy_port": True}, "already in use"),
    ],
)
def test_each_missing_prerequisite_names_its_fix(tmp_path, kwargs, message):
    result = run_preflight(tmp_path, **kwargs)

    assert result.returncode == 1
    assert message in result.stderr


def test_passes_when_everything_is_available(tmp_path):
    result = run_preflight(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_small_model_is_optional_when_routing_is_off(tmp_path, monkeypatch):
    monkeypatch.setenv("ROUTING_ENABLED", "false")

    result = run_preflight(tmp_path, models=["phi3:latest"])

    assert result.returncode == 0, result.stderr


def test_hosted_large_tier_needs_no_local_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LARGE_MODEL", "claude-haiku-5-5")

    result = run_preflight(tmp_path, models=["llama3.2:3b"])

    assert result.returncode == 0, result.stderr


def test_both_tiers_hosted_still_passes_on_old_bash(tmp_path, monkeypatch):
    monkeypatch.setenv("LARGE_MODEL", "claude-haiku-5-5")
    monkeypatch.setenv("SMALL_MODEL", "gpt-5.5")

    result = run_preflight(tmp_path, models=[])

    assert result.returncode == 0, result.stderr
    assert "no local models" in result.stdout
