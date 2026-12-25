import json

from jagx_sharp.config import Settings


def test_jagx_environment_aliases_are_loaded(monkeypatch):
    monkeypatch.setenv("JAGX_ENV", "production")
    monkeypatch.setenv("JAGX_API_KEY", "test-secret")
    monkeypatch.setenv("JAGX_CORS_ORIGINS", json.dumps(["https://app.example.test"]))
    monkeypatch.setenv("JAGX_MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("JAGX_DEFAULT_PROVIDER", "cloudflare")
    monkeypatch.setenv("JAGX_ALLOW_PROVIDER_FALLBACK", "false")
    monkeypatch.setenv("JAGX_CLOUDFLARE_AI_BASE_URL", "https://worker.example.test")
    monkeypatch.setenv("JAGX_CLOUDFLARE_AI_API_KEY", "worker-secret")
    monkeypatch.setenv("CLOUDFLARE_AI_MODEL", "@cf/openai/gpt-oss-120b")
    monkeypatch.setenv("CLOUDFLARE_VISION_MODEL", "@cf/qwen/qwen3.8-27b")
    monkeypatch.setenv("JAGX_QWEN_LOCAL_ENABLED", "true")

    settings = Settings(_env_file=None)
    assert settings.environment == "production"
    assert settings.api_key == "test-secret"
    assert settings.cors_origins == ["https://app.example.test"]
    assert settings.max_upload_mb == 5
    assert settings.default_provider == "cloudflare"
    assert settings.allow_provider_fallback is False
    assert settings.cloudflare_ai_base_url == "https://worker.example.test"
    assert settings.cloudflare_ai_api_key == "worker-secret"
    assert settings.cloudflare_ai_model == "@cf/openai/gpt-oss-120b"
    assert settings.cloudflare_vision_model == "@cf/qwen/qwen3.8-27b"
    assert settings.qwen_local_enabled is True



def test_auto_provider_is_the_default(monkeypatch):
    monkeypatch.delenv("JAGX_DEFAULT_PROVIDER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.default_provider == "auto"


def test_cloudflare_model_defaults_are_split_by_modality(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_AI_MODEL", raising=False)
    monkeypatch.delenv("CLOUDFLARE_VISION_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.cloudflare_ai_model == "@cf/openai/gpt-oss-120b"
    assert settings.cloudflare_vision_model == "@cf/qwen/qwen3.8-27b"



def test_jagx_owned_model_endpoint_configuration(monkeypatch):
    monkeypatch.setenv("JAGX_OWN_MODEL_ENABLED", "true")
    monkeypatch.setenv("JAGX_OWN_MODEL_BASE_URL", "https://jagx-inference.example.test/v1")
    monkeypatch.setenv("JAGX_OWN_MODEL_API_KEY", "test-owned-model-key")
    monkeypatch.setenv("JAGX_OWN_MODEL_ID", "jagwax/JagX-Seed-Model")
    settings = Settings(_env_file=None)
    assert settings.jagx_model_enabled is True
    assert settings.jagx_model_base_url == "https://jagx-inference.example.test/v1"
    assert settings.jagx_model_api_key == "test-owned-model-key"
    assert settings.jagx_model_id == "jagwax/JagX-Seed-Model"
