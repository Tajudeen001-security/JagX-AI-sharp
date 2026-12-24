import json

from jagx_sharp.config import Settings


def test_jagx_environment_aliases_are_loaded(monkeypatch):
    monkeypatch.setenv("JAGX_ENV", "production")
    monkeypatch.setenv("JAGX_API_KEY", "test-secret")
    monkeypatch.setenv("JAGX_CORS_ORIGINS", json.dumps(["https://app.example.test"]))
    monkeypatch.setenv("JAGX_MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("JAGX_DEFAULT_PROVIDER", "cloudflare")
    monkeypatch.setenv("JAGX_ALLOW_PROVIDER_FALLBACK", "false")

    settings = Settings(_env_file=None)
    assert settings.environment == "production"
    assert settings.api_key == "test-secret"
    assert settings.cors_origins == ["https://app.example.test"]
    assert settings.max_upload_mb == 5
    assert settings.default_provider == "cloudflare"
    assert settings.allow_provider_fallback is False
