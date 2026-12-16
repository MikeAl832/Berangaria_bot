import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from berangaria.config import (
    DEEPSEEK_API_URL,
    OPENROUTER_API_URL,
    _ensure_local_no_proxy,
    _required_price,
    _required_str,
    _resolve_chat_api_url,
)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MANAGED_ENV_KEYS = frozenset({
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "qdrant_host",
    "qdrant_path",
    "telegram_bot_token",
    "deepseek_api_key",
    "api_key",
    "openrouter_api_key",
    "chat_api_key",
    "gemini_api_key",
    "bot_chat_provider",
    "chat_api_url",
    "bot_config_file",
})


def _import_config_in_subprocess(extra_env: dict[str, str]) -> dict[str, object]:
    """Import berangaria.config in an isolated subprocess without reading .env."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key.lower() not in _MANAGED_ENV_KEYS
    }
    env.update({
        "TELEGRAM_BOT_TOKEN": "test-token",
        "DEEPSEEK_API_KEY": "test-deepseek-key",
        "OPENROUTER_API_KEY": "test-openrouter-key",
        "GEMINI_API_KEY": "test-gemini-key",
    })
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_PROJECT_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(_PROJECT_ROOT)
    )
    env.update(extra_env)

    script = (
        "import json, os, dotenv; "
        "dotenv.load_dotenv = lambda *a, **kw: False; "
        "import berangaria.config as cfg; "
        "print(json.dumps({"
        "'HTTP_PROXY': os.environ.get('HTTP_PROXY'), "
        "'HTTPS_PROXY': os.environ.get('HTTPS_PROXY'), "
        "'no_proxy': os.environ.get('no_proxy'), "
        "'NO_PROXY': os.environ.get('NO_PROXY'), "
        "'MEM0_TELEMETRY': os.environ.get('MEM0_TELEMETRY'), "
        "'QDRANT_HOST': cfg.QDRANT_HOST, "
        "'CHAT_PROVIDER': cfg.CHAT_PROVIDER, "
        "'CHAT_API_URL': cfg.CHAT_API_URL, "
        "'CHAT_API_KEY': cfg.CHAT_API_KEY"
        "}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_PROJECT_ROOT),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def test_required_str_accepts_nonempty_and_strips():
    assert _required_str({"model": "  foo/bar  "}, "model") == "foo/bar"


@pytest.mark.parametrize("value", [None, "", "   ", 1, True])
def test_required_str_rejects_missing_or_blank(value):
    data = {} if value is None else {"model": value}
    with pytest.raises(ValueError, match="model"):
        _required_str(data, "model")


def test_required_price_accepts_zero_and_int():
    assert _required_price({"price_completion": 0}, "price_completion") == 0.0
    assert _required_price({"price_completion": 1}, "price_completion") == 1.0


@pytest.mark.parametrize("value", [None, -0.01, True, False, "0.10", []])
def test_required_price_rejects_invalid(value):
    data = {} if value is None else {"price_completion": value}
    with pytest.raises(ValueError, match="price_completion"):
        _required_price(data, "price_completion")


def test_config_source_has_no_utf8_bom_and_parses_as_utf8():
    config_path = _PROJECT_ROOT / "berangaria" / "config.py"
    raw = config_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    ast.parse(config_path.read_text(encoding="utf-8"))


def test_ensure_local_no_proxy_preserves_proxies_and_sets_local_hosts():
    env = {
        "HTTP_PROXY": "http://proxy.internal:8080",
        "HTTPS_PROXY": "http://proxy.internal:8443",
    }
    merged = _ensure_local_no_proxy(env, qdrant_host="qdrant")
    assert merged == "localhost,127.0.0.1,qdrant"
    assert env["HTTP_PROXY"] == "http://proxy.internal:8080"
    assert env["HTTPS_PROXY"] == "http://proxy.internal:8443"
    assert env["no_proxy"] == "localhost,127.0.0.1,qdrant"
    assert "NO_PROXY" not in env


def test_ensure_local_no_proxy_merges_existing_entries_without_duplicates():
    env = {"no_proxy": "corp.local, LOCALHOST, 10.0.0.0/8, , qdrant"}
    merged = _ensure_local_no_proxy(env, qdrant_host="qdrant")
    assert merged == "corp.local,LOCALHOST,10.0.0.0/8,qdrant,127.0.0.1"
    assert env["no_proxy"] == merged


def test_ensure_local_no_proxy_keeps_uppercase_no_proxy_consistent_when_set():
    env = {"NO_PROXY": "corp.local,10.0.0.0/8"}
    merged = _ensure_local_no_proxy(env, qdrant_host="qdrant")
    assert merged == "corp.local,10.0.0.0/8,localhost,127.0.0.1,qdrant"
    assert env["no_proxy"] == merged
    assert env["NO_PROXY"] == merged


def test_ensure_local_no_proxy_merges_both_lower_and_upper_no_proxy():
    env = {"no_proxy": "a.local,shared.local", "NO_PROXY": "shared.local,b.local"}
    merged = _ensure_local_no_proxy(env, qdrant_host="qdrant")
    assert merged == "a.local,shared.local,b.local,localhost,127.0.0.1,qdrant"
    assert env["no_proxy"] == merged
    assert env["NO_PROXY"] == merged


@pytest.mark.parametrize(
    ("qdrant_host", "expected"),
    [
        ("", "localhost,127.0.0.1"),
        ("   ", "localhost,127.0.0.1"),
        ("127.0.0.1", "localhost,127.0.0.1"),
        ("[::1]", "localhost,127.0.0.1,::1"),
        ("qdrant.internal", "localhost,127.0.0.1,qdrant.internal"),
    ],
)
def test_ensure_local_no_proxy_qdrant_host_variants(qdrant_host, expected):
    env: dict[str, str] = {}
    assert _ensure_local_no_proxy(env, qdrant_host=qdrant_host) == expected
    assert env["no_proxy"] == expected


def test_importing_config_preserves_operator_proxies_and_merges_no_proxy():
    result = _import_config_in_subprocess({
        "HTTP_PROXY": "http://proxy.internal:8080",
        "HTTPS_PROXY": "http://proxy.internal:8443",
        "no_proxy": "corp.local,10.0.0.0/8",
        "QDRANT_HOST": "qdrant",
    })
    assert result["HTTP_PROXY"] == "http://proxy.internal:8080"
    assert result["HTTPS_PROXY"] == "http://proxy.internal:8443"
    assert result["MEM0_TELEMETRY"] == "false"
    assert result["QDRANT_HOST"] == "qdrant"
    assert result["no_proxy"] == "corp.local,10.0.0.0/8,localhost,127.0.0.1,qdrant"


def test_importing_config_ensures_local_and_qdrant_when_no_proxy_unset():
    result = _import_config_in_subprocess({
        "HTTP_PROXY": "http://proxy.internal:8080",
        "HTTPS_PROXY": "http://proxy.internal:8443",
        "QDRANT_HOST": "qdrant",
    })
    assert result["HTTP_PROXY"] == "http://proxy.internal:8080"
    assert result["HTTPS_PROXY"] == "http://proxy.internal:8443"
    assert result["no_proxy"] == "localhost,127.0.0.1,qdrant"


def test_importing_config_preserves_uppercase_no_proxy():
    result = _import_config_in_subprocess({
        "NO_PROXY": "svc.internal",
        "QDRANT_HOST": "qdrant",
    })
    expected = "svc.internal,localhost,127.0.0.1,qdrant"
    assert result["no_proxy"] == expected
    assert result["NO_PROXY"] == expected


def test_resolve_chat_api_url_ignores_stale_yaml_url_when_provider_overridden():
    yaml_openrouter = {
        "chat_provider": "openrouter",
        "chat_api_url": "https://openrouter.ai/api/v1/chat/completions",
    }
    assert (
        _resolve_chat_api_url("deepseek", env={}, yaml_config=yaml_openrouter)
        == DEEPSEEK_API_URL
    )
    assert (
        _resolve_chat_api_url(
            "deepseek",
            env={"CHAT_API_URL": "https://proxy.example/v1/chat/completions"},
            yaml_config=yaml_openrouter,
        )
        == "https://proxy.example/v1/chat/completions"
    )
    assert (
        _resolve_chat_api_url("openrouter", env={}, yaml_config=yaml_openrouter)
        == "https://openrouter.ai/api/v1/chat/completions"
    )

    yaml_custom_deepseek = {
        "chat_provider": "deepseek",
        "chat_api_url": "https://custom.deepseek.internal/chat/completions",
    }
    assert (
        _resolve_chat_api_url("openrouter", env={}, yaml_config=yaml_custom_deepseek)
        == OPENROUTER_API_URL
    )
    assert (
        _resolve_chat_api_url("deepseek", env={}, yaml_config=yaml_custom_deepseek)
        == "https://custom.deepseek.internal/chat/completions"
    )


def test_importing_config_env_provider_override_does_not_leak_key_to_yaml_url(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "chat_provider: openrouter\n"
        "model: google/gemini-4-hydrogen\n"
        "chat_api_url: https://openrouter.ai/api/v1/chat/completions\n"
        "price_prompt_cache_miss: 0.75\n"
        "price_prompt_cache_hit: 0.0375\n"
        "price_prompt_cache_write: 0.0417\n"
        "price_completion: 3.75\n",
        encoding="utf-8",
    )

    overridden = _import_config_in_subprocess({
        "BOT_CONFIG_FILE": str(cfg_file),
        "BOT_CHAT_PROVIDER": "deepseek",
    })
    assert overridden["CHAT_PROVIDER"] == "deepseek"
    assert overridden["CHAT_API_URL"] == DEEPSEEK_API_URL
    assert overridden["CHAT_API_KEY"] == "test-deepseek-key"

    explicit_url = _import_config_in_subprocess({
        "BOT_CONFIG_FILE": str(cfg_file),
        "BOT_CHAT_PROVIDER": "deepseek",
        "CHAT_API_URL": "https://proxy.deepseek.local/chat/completions",
    })
    assert explicit_url["CHAT_PROVIDER"] == "deepseek"
    assert explicit_url["CHAT_API_URL"] == "https://proxy.deepseek.local/chat/completions"

    matching = _import_config_in_subprocess({
        "BOT_CONFIG_FILE": str(cfg_file),
        "BOT_CHAT_PROVIDER": "openrouter",
    })
    assert matching["CHAT_PROVIDER"] == "openrouter"
    assert matching["CHAT_API_URL"] == "https://openrouter.ai/api/v1/chat/completions"
    assert matching["CHAT_API_KEY"] == "test-openrouter-key"
