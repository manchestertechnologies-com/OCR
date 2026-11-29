"""The login (APP_PASSWORD, set on the server only) and the "starting up" screen."""
import base64

import pytest
from fastapi.testclient import TestClient


def _login(user: str, password: str) -> dict:
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


@pytest.fixture
def client(tmp_data, monkeypatch):
    for name in ("SUPABASE_URL", "SUPABASE_SERVICE_KEY", "APP_PASSWORD", "APP_USERNAME"):
        monkeypatch.delenv(name, raising=False)
    from examocr.api.app import app
    with TestClient(app) as c:
        yield c


def test_no_password_set_means_no_login(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/projects").status_code == 200


def test_password_protects_everything(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    monkeypatch.setenv("APP_USERNAME", "teacher")
    r = client.get("/")
    assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Basic")
    for path in ("/api/projects", "/static/styles.css", "/api/version"):
        assert client.get(path).status_code == 401, path
    assert client.get("/", headers=_login("teacher", "wrong")).status_code == 401
    assert client.get("/", headers=_login("admin", "s3cret")).status_code == 401
    assert client.get("/", headers={"Authorization": "Basic !!not-base64"}).status_code == 401
    assert client.get("/", headers={"Authorization": "Bearer s3cret"}).status_code == 401
    ok = _login("teacher", "s3cret")
    for path in ("/", "/api/projects", "/static/styles.css", "/api/version"):
        assert client.get(path, headers=ok).status_code == 200, path


def test_default_username_is_admin(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "pw:with:colons")
    assert client.get("/", headers=_login("admin", "pw:with:colons")).status_code == 200


def test_healthz_needs_no_login(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"ok": True, "ready": True}


def test_starting_up_screen_while_papers_are_restored(client):
    import examocr.api.app as appmod
    appmod.READY.clear()
    try:
        page = client.get("/")
        assert page.status_code == 503 and "Restoring your saved papers" in page.text
        assert client.get("/api/projects").status_code == 503
        assert client.get("/static/styles.css").status_code == 200       # the page's own files still load
        assert client.get("/healthz").json() == {"ok": True, "ready": False}
    finally:
        appmod.READY.set()
    assert client.get("/").status_code == 200
