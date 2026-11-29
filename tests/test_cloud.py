"""Saved papers kept in Supabase Storage (examocr/cloud.py) - against a fake storage, no network."""
import json
import os
import time
import urllib.parse

import pytest

from examocr import cloud

NOT_FOUND = (400, b'{"statusCode":"404","error":"not_found","message":"Object not found"}')


class FakeStorage:
    """Answers like the Supabase Storage API, objects kept in a dict."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.offline = False

    def __call__(self, method, path, *, content=None, json_body=None, headers=None, timeout=0):
        if self.offline:
            raise cloud.CloudError("cannot reach storage: ConnectError")
        self.calls.append((method, path))
        bucket, _, key = path.partition("/")
        assert bucket == "test-bucket"
        key = urllib.parse.unquote(key)
        if method == "GET":
            return (200, self.objects[key]) if key in self.objects else NOT_FOUND
        if method == "POST":
            assert headers["x-upsert"] == "true"
            self.objects[key] = content
            return 200, b'{"Key": "x"}'
        if method == "DELETE":
            for k in json_body["prefixes"]:
                self.objects.pop(k, None)
            return 200, b"[]"
        raise AssertionError(method)

    def manifest(self) -> dict:
        return json.loads(self.objects[cloud.MANIFEST])["files"]

    def uploads(self) -> int:
        return sum(1 for m, p in self.calls if m == "POST" and not p.endswith(cloud.MANIFEST))


@pytest.fixture
def fake(tmp_data, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", "service-key")
    monkeypatch.setenv("SUPABASE_BUCKET", "test-bucket")
    st = FakeStorage()
    monkeypatch.setattr(cloud, "_http", st)
    monkeypatch.setattr(cloud, "_state", cloud._State())
    monkeypatch.setattr(cloud, "_thread", None)
    return st


def _write(root, rel, data: bytes):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _papers(root):
    _write(root, "projects/abc123/project.json", b'{"id": "abc123"}')
    _write(root, "projects/abc123/pages/p001.png", b"\x89PNG page one")
    _write(root, "projects/abc123/source/Thermodynamics (1).pdf", b"%PDF original")
    _write(root, "mathpix_usage.json", b'{"2026-11": {"images": 5, "usd": 0.01}}')
    _write(root, "projects/abc123/project.json.1a2b3c4d.tmp", b"half written")   # never kept
    _write(root, "uploads/leftover.bin", b"not kept")


KEPT = {"projects/abc123/project.json", "projects/abc123/pages/p001.png",
        "projects/abc123/source/Thermodynamics (1).pdf", "mathpix_usage.json"}


def test_key_headers_for_new_and_old_supabase_keys():
    assert cloud.auth_headers("sb_secret_abc") == {"apikey": "sb_secret_abc"}            # new: no Bearer
    assert cloud.auth_headers(" eyJhbGciOi.x.y ") == {"apikey": "eyJhbGciOi.x.y",
                                                      "Authorization": "Bearer eyJhbGciOi.x.y"}


def test_off_without_settings(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_KEY", raising=False)
    assert not cloud.enabled() and cloud.error() is None


def test_save_then_restore_on_an_empty_server(fake, tmp_data, tmp_path_factory, monkeypatch):
    _papers(tmp_data)
    assert cloud.restore() == 0                       # first start: empty bucket
    assert cloud.sync() == {"uploaded": 4, "deleted": 0}
    assert set(fake.manifest()) == KEPT
    key = fake.manifest()["projects/abc123/source/Thermodynamics (1).pdf"]["key"]
    assert key.startswith("projects/abc123/source/") and " " not in key and key.endswith(".pdf")

    # a new, empty server (Render after a restart)
    fresh = tmp_path_factory.mktemp("fresh")
    from examocr import store
    monkeypatch.setattr(store, "data_dir", lambda: fresh)
    monkeypatch.setattr(cloud, "_state", cloud._State())
    assert cloud.restore() == 4
    for rel in KEPT:
        assert (fresh / rel).read_bytes() == (tmp_data / rel).read_bytes(), rel
        assert (fresh / rel).stat().st_mtime_ns == fake.manifest()[rel]["mtime_ns"]
    assert not (fresh / "uploads" / "leftover.bin").exists()
    before = fake.uploads()
    assert cloud.sync() == {"uploaded": 0, "deleted": 0}   # restored files are not sent again
    assert fake.uploads() == before


def test_only_changes_are_sent_and_removals_follow(fake, tmp_data):
    _papers(tmp_data)
    cloud.restore()
    cloud.sync()
    before = fake.uploads()
    p = _write(tmp_data, "projects/abc123/project.json", b'{"id": "abc123", "edited": true}')
    later = time.time_ns() + 5_000_000_000
    os.utime(p, ns=(later, later))
    assert cloud.sync() == {"uploaded": 1, "deleted": 0}
    assert fake.uploads() == before + 1
    assert fake.objects["projects/abc123/project.json"] == b'{"id": "abc123", "edited": true}'

    (tmp_data / "projects/abc123/pages/p001.png").unlink()    # e.g. a removed question's crop
    assert cloud.sync() == {"uploaded": 0, "deleted": 1}
    assert "projects/abc123/pages/p001.png" not in fake.objects
    assert "projects/abc123/pages/p001.png" not in fake.manifest()


def test_failed_restore_never_touches_the_saved_papers(fake, tmp_data):
    fake.objects[cloud.MANIFEST] = json.dumps({"files": {"projects/x/project.json": {
        "key": "projects/x/project.json", "size": 3, "mtime_ns": 1}}}).encode()
    fake.objects["projects/x/project.json"] = b"{ }"
    fake.offline = True                                      # e.g. the Supabase project is paused
    with pytest.raises(cloud.CloudError):
        cloud.restore()
    assert "could not be loaded" in cloud.error()
    _papers(tmp_data)
    fake.offline = False
    assert cloud.sync() == {"skipped": True}                 # an empty server never overwrites the bucket
    assert not any(m in ("POST", "DELETE") for m, _ in fake.calls)
    assert set(fake.objects) == {cloud.MANIFEST, "projects/x/project.json"}


def test_too_big_files_are_skipped(fake, tmp_data, monkeypatch):
    monkeypatch.setattr(cloud, "MAX_FILE", 20)
    _write(tmp_data, "projects/abc123/project.json", b"{}")
    _write(tmp_data, "projects/abc123/source/huge.pdf", b"x" * 100)
    cloud.restore()
    assert cloud.sync() == {"uploaded": 1, "deleted": 0}
    assert set(fake.manifest()) == {"projects/abc123/project.json"}


def test_odd_paths_in_the_list_are_not_written(fake, tmp_data):
    fake.objects[cloud.MANIFEST] = json.dumps({"files": {"../outside.txt": {
        "key": "evil", "size": 1, "mtime_ns": 1}}}).encode()
    fake.objects["evil"] = b"x"
    assert cloud.restore() == 0
    assert not (tmp_data.parent / "outside.txt").exists()


def test_server_restores_on_start_and_saves_on_stop(fake, tmp_data):
    """The app: papers come back while it shows "starting up"; the latest work is saved when it stops."""
    from fastapi.testclient import TestClient

    import examocr.api.app as appmod
    usage = b'{"2026-11": {"images": 9, "usd": 0.018}}'
    fake.objects["mathpix_usage.json"] = usage
    fake.objects[cloud.MANIFEST] = json.dumps({"files": {"mathpix_usage.json": {
        "key": "mathpix_usage.json", "size": len(usage), "mtime_ns": 1_700_000_000_000_000_000}}}).encode()
    with TestClient(appmod.app) as c:
        for _ in range(200):
            if c.get("/healthz").json()["ready"]:
                break
            time.sleep(0.02)
        assert c.get("/healthz").json()["ready"] is True
        assert (tmp_data / "mathpix_usage.json").read_bytes() == usage
        assert c.get("/api/version").json()["storage_error"] is None
        _write(tmp_data, "projects/new123/project.json", b'{"id": "new123"}')
    assert fake.objects["projects/new123/project.json"] == b'{"id": "new123"}'   # saved on stop
