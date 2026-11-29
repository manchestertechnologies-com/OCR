"""Keeps data/ in Supabase Storage, so papers survive a server that forgets its files.

Render's free plan wipes the server's files on every restart, deploy and idle sleep. With
SUPABASE_URL and SUPABASE_SERVICE_KEY set, the server
  - restore(): copies every saved file back from the bucket when it starts, and
  - sync():    copies new / changed files up (every ~15 s, and once more when it stops),
               and removes from the bucket what was removed here.
Without those two settings nothing here runs: the app uses the local data/ folder as always.

What is kept: data/projects/** (project.json, page images, crops, the original upload) and
data/mathpix_usage.json (so the monthly spending cap survives restarts too). Temp files
(*.tmp) are skipped.

The bucket holds manifest.json - {path: {key, size, mtime_ns}} - so restoring needs one
request for the list, not one per folder. A file is uploaded, then the manifest is written,
then removed files are deleted: a stop in between leaves at worst an unused file behind,
never a manifest that points at nothing.

Safety: if restore() fails (e.g. Supabase paused the project after a week without use),
sync stays off until the next start, so an empty server never overwrites the saved papers.
"""
from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import os
import re
import threading
import time
import urllib.parse
from pathlib import Path

log = logging.getLogger(__name__)

MANIFEST = "manifest.json"
MAX_FILE = 50 * 1024 * 1024          # Supabase free plan: largest file it accepts
INTERVAL_S = 15.0
_SAFE_KEY = re.compile(r"^[A-Za-z0-9._/-]+$")


class CloudError(Exception):
    """Supabase Storage could not be used (no internet, wrong key, missing bucket, paused ...)."""


class _State:
    def __init__(self):
        self.ok = False                  # restore() worked: sync() may write to the bucket
        self.error: str | None = None    # why it did not (shown on the page)
        self.manifest: dict[str, dict] = {}


_state = _State()
_lock = threading.Lock()
_stop = threading.Event()
_thread: threading.Thread | None = None


def enabled() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"))


def error() -> str | None:
    return _state.error if enabled() else None


def _bucket() -> str:
    return os.environ.get("SUPABASE_BUCKET") or "genprep-data"


def _root() -> Path:
    from . import store                  # store.data_dir: the tests point it at a temp folder
    return store.data_dir()


def auth_headers(key: str) -> dict:
    """New Supabase secret keys (sb_secret_...) are not JWTs: they go in `apikey` only - sent as
    a Bearer token too, Supabase answers "Invalid JWT". The older service_role key (a JWT,
    eyJ...) goes in both."""
    key = key.strip()
    return {"apikey": key} if key.startswith("sb_") else {"apikey": key, "Authorization": f"Bearer {key}"}


def _http(method: str, path: str, *, content: bytes | None = None, json_body=None,
          headers: dict | None = None, timeout: float = 120.0) -> tuple[int, bytes]:
    """One Supabase Storage request -> (status, body). Replaced by a fake in the tests."""
    import httpx
    base = os.environ["SUPABASE_URL"].strip().rstrip("/")
    h = {**auth_headers(os.environ["SUPABASE_SERVICE_KEY"]), **(headers or {})}
    try:
        r = httpx.request(method, f"{base}/storage/v1/object/{path}", content=content, json=json_body,
                          headers=h, timeout=timeout)
    except httpx.HTTPError as e:
        raise CloudError(f"cannot reach storage: {type(e).__name__}") from None
    return r.status_code, r.content


def _obj(key: str) -> str:
    return f"{_bucket()}/{urllib.parse.quote(key, safe='/')}"


def _not_found(status: int, body: bytes) -> bool:
    # Supabase answers a missing object with 404, or (older versions) 400 + "not_found"
    return status == 404 or (status == 400 and (b"not_found" in body or b"not found" in body.lower()))


def _check(status: int, body: bytes, what: str) -> None:
    if status not in (200, 201):
        msg = body[:200].decode("utf-8", "replace")
        raise CloudError(f"{what} failed (HTTP {status}): {msg}")


def key_for(rel: str) -> str:
    """The object name for a file. Plain names are kept (readable in the Supabase dashboard);
    a name with spaces, brackets or non-English letters gets a stable hashed name instead."""
    if _SAFE_KEY.match(rel):
        return rel
    folder, _, name = rel.rpartition("/")
    hashed = hashlib.sha1(name.encode("utf-8")).hexdigest()[:16] + Path(name).suffix.lower()
    return f"{folder}/{hashed}" if folder else hashed


def _kept(rel: str) -> bool:
    if ".tmp" in Path(rel).name:
        return False
    return rel == "mathpix_usage.json" or rel.startswith("projects/")


def _scan(root: Path) -> dict[str, tuple[int, int]]:
    """Local files to keep -> (size, mtime_ns)."""
    out: dict[str, tuple[int, int]] = {}
    for p in [root / "mathpix_usage.json", *sorted((root / "projects").rglob("*"))]:
        try:
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if _kept(rel):
                st = p.stat()
                out[rel] = (st.st_size, st.st_mtime_ns)
        except (FileNotFoundError, ValueError):
            continue                     # removed while scanning
    return out


def _safe_rel(rel: str) -> bool:
    parts = Path(rel).parts
    return bool(parts) and not Path(rel).is_absolute() and ".." not in parts and _kept(rel)


def restore() -> int:
    """Copy every saved file missing here (or of another size) back from the bucket.
    Returns how many were downloaded. On success sync() may write; on failure it stays off."""
    with _lock:
        _state.ok = False
        try:
            status, body = _http("GET", _obj(MANIFEST))
            if _not_found(status, body):
                files: dict[str, dict] = {}                     # first start: empty bucket
            else:
                _check(status, body, "reading the saved-files list")
                files = json.loads(body).get("files", {})
            root = _root()
            got = 0
            for rel, meta in files.items():
                if not _safe_rel(rel):
                    log.warning("storage: skipped odd path %r", rel)
                    continue
                p = root / rel
                if p.is_file() and p.stat().st_size == meta["size"]:
                    continue
                status, data = _http("GET", _obj(meta["key"]))
                _check(status, data, f"downloading {rel}")
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(p.name + ".restore.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, p)
                os.utime(p, ns=(meta["mtime_ns"], meta["mtime_ns"]))   # same as listed: not uploaded again
                got += 1
            _state.manifest = files
            _state.ok, _state.error = True, None
            log.info("storage: %d saved files, %d downloaded", len(files), got)
            return got
        except (CloudError, ValueError, KeyError, OSError) as e:
            _state.error = (f"Saved papers could not be loaded from storage ({e}). New work is NOT being "
                            "saved. Check the Supabase project (it pauses after a week without use), then "
                            "restart the server.")
            log.error("storage: restore failed - saving is off until the next start: %s", e)
            raise CloudError(str(e)) from None


def sync() -> dict:
    """Upload new / changed files, write the manifest, delete what was removed here."""
    if not _state.ok:
        return {"skipped": True}
    with _lock:
        root, old = _root(), _state.manifest
        new: dict[str, dict] = {}
        uploaded = 0
        for rel, (size, mtime) in _scan(root).items():
            prev = old.get(rel)
            if prev and prev["size"] == size and prev["mtime_ns"] == mtime:
                new[rel] = prev
                continue
            if size > MAX_FILE:
                log.warning("storage: %s is %.0f MB - over the 50 MB limit, not saved", rel, size / 1e6)
                if prev:
                    new[rel] = prev
                continue
            p = root / rel
            try:
                data = p.read_bytes()
                st = p.stat()
            except FileNotFoundError:
                continue                                        # removed meanwhile
            if (st.st_size, st.st_mtime_ns) != (size, mtime):   # still being written: next round
                if prev:
                    new[rel] = prev
                continue
            key = key_for(rel)
            ctype = mimetypes.guess_type(rel)[0] or "application/octet-stream"
            status, body = _http("POST", _obj(key), content=data,
                                 headers={"x-upsert": "true", "content-type": ctype, "cache-control": "no-cache"})
            _check(status, body, f"saving {rel}")
            new[rel] = {"key": key, "size": size, "mtime_ns": mtime}
            uploaded += 1
        gone = sorted({m["key"] for r, m in old.items() if r not in new} - {m["key"] for m in new.values()})
        if uploaded or gone or set(old) != set(new):
            body_bytes = json.dumps({"version": 1, "saved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "files": new}, indent=1).encode("utf-8")
            status, body = _http("POST", _obj(MANIFEST), content=body_bytes,
                                 headers={"x-upsert": "true", "content-type": "application/json",
                                          "cache-control": "no-cache"})
            _check(status, body, "saving the saved-files list")
        _state.manifest = new
        for i in range(0, len(gone), 500):                      # after the manifest: never points at nothing
            status, body = _http("DELETE", _bucket(), json_body={"prefixes": gone[i:i + 500]})
            if status not in (200, 201):
                log.warning("storage: could not delete %d old files (HTTP %s)", len(gone[i:i + 500]), status)
        if uploaded or gone:
            log.info("storage: saved %d files, removed %d", uploaded, len(gone))
        return {"uploaded": uploaded, "deleted": len(gone)}


def start(interval: float = INTERVAL_S) -> None:
    """Sync in the background every `interval` seconds (after a successful restore)."""
    global _thread
    if not _state.ok or (_thread and _thread.is_alive()):
        return
    _stop.clear()

    def loop():
        while not _stop.wait(interval):
            try:
                sync()
            except Exception as e:                              # keep trying: the next round may work
                log.warning("storage: saving failed, will retry: %s", e)

    _thread = threading.Thread(target=loop, daemon=True, name="storage-sync")
    _thread.start()


def stop() -> None:
    """Server stopping: one last sync, so the latest changes are kept."""
    _stop.set()
    try:
        sync()
    except Exception as e:
        log.warning("storage: last save before stopping failed: %s", e)
