"""Authentication middleware tests."""

from fastapi.testclient import TestClient

import jagx_sharp.main as main


def test_protected_api_requires_server_api_key(monkeypatch):
    monkeypatch.setattr(main.settings, "api_key", "unit-test-secret")
    client = TestClient(main.app)

    assert client.get("/health").status_code == 200
    assert client.get("/v1/capabilities").status_code == 401
    response = client.get("/v1/capabilities", headers={"X-API-Key": "unit-test-secret"})
    assert response.status_code == 200
