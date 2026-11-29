"""FastAPI server: upload a paper, watch it process, review/edit crops, export.

Run:  uvicorn examocr.api.app:app --reload     then open http://127.0.0.1:8000
"""
from __future__ import annotations

import io
import json
import mimetypes
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import pipeline, store
from ..config import ROOT, available_exams
from ..export import build_docx, build_html
from ..ingest import IMAGE_EXT, WORD_EXT
from ..schemas import Box
from ..verify import hash_check, roundtrip

# Set once the saved papers are in place. Locally that is at once; with cloud storage
# (examocr/cloud.py) it is after they are copied back, which runs in the background so the
# server answers straight away (Render waits for that) and shows "restoring" meanwhile.
READY = threading.Event()
READY.set()


def _startup() -> None:
    from .. import cloud
    if cloud.enabled():
        try:
            cloud.restore()
        except cloud.CloudError:
            pass                         # logged; the page shows cloud.error()
    store.mark_interrupted()
    store.requeue_reading()              # boxes still being read when the server stopped
    if cloud.enabled():
        cloud.start()
    READY.set()


@asynccontextmanager
async def lifespan(_app):
    from .. import cloud
    if cloud.enabled():
        READY.clear()
        threading.Thread(target=_startup, daemon=True, name="restore").start()
    else:
        _startup()
    from ..ocr.router import preload_models
    preload_models()
    yield
    if cloud.enabled() and READY.is_set():
        cloud.stop()                     # the latest changes, before the server goes


mimetypes.add_type("application/wasm", ".wasm")     # Ketcher's chemistry engine (Windows lacks it)
# No /docs, /redoc or /openapi.json: the endpoint descriptions name the reading service,
# which clients are not shown.
app = FastAPI(title="Exam paper OCR", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class QuietShutdown:
    """Ctrl+C cancels the requests still running (a crop being read takes a minute). That is
    expected, not an error: end them quietly instead of printing a traceback for each one."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        import asyncio
        started = False

        async def track(msg):
            nonlocal started
            started = started or msg["type"] == "http.response.start"
            await send(msg)
        try:
            await self.inner(scope, receive, track)
        except (asyncio.CancelledError, KeyboardInterrupt):
            if scope["type"] != "http":
                return
            import logging
            logging.getLogger("uvicorn.error").info("stopped while %s %s was running",
                                                    scope.get("method"), scope.get("path"))
            if not started:
                try:
                    await send({"type": "http.response.start", "status": 503,
                                "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body",
                                "body": b'{"detail": "The server was stopped. Start it again and redraw this box."}'})
                except Exception:
                    pass


RESTORING_PAGE = b"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="4"><title>GENPREP - starting</title>
<style>body{font:16px system-ui,sans-serif;display:grid;place-items:center;height:100vh;margin:0;background:#f4f4f2;color:#1c1b19}
div{text-align:center}p{color:#77746d}</style></head>
<body><div><h2>Starting up&hellip;</h2><p>Restoring your saved papers. This page refreshes by itself.</p></div></body></html>"""


def _login_ok(scope) -> bool:
    """HTTP Basic login, only when APP_PASSWORD is set (on the server; never locally)."""
    import base64
    import os
    import secrets
    password = os.environ.get("APP_PASSWORD")
    if not password:
        return True
    user = os.environ.get("APP_USERNAME") or "admin"
    auth = dict(scope.get("headers") or []).get(b"authorization", b"")
    if not auth[:6].lower() == b"basic ":
        return False
    try:
        got_user, _, got_pw = base64.b64decode(auth[6:].strip()).decode("utf-8").partition(":")
    except ValueError:
        return False
    return (secrets.compare_digest(got_user.encode(), user.encode())
            & secrets.compare_digest(got_pw.encode(), password.encode()))


class Gate:
    """Before anything else: the login (when a password is set), and while saved papers are
    still being restored, a "starting up" answer instead of an empty app. /healthz always
    answers, so the host sees the server as up."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/healthz":
            return await self.inner(scope, receive, send)
        if not _login_ok(scope):
            return await _reply(send, 401, b"Login required.", b"text/plain; charset=utf-8",
                                [(b"www-authenticate", b'Basic realm="GENPREP", charset="UTF-8"')])
        if not READY.is_set():
            if scope.get("path", "").startswith("/api/"):
                return await _reply(send, 503, b'{"detail": "Starting up: restoring saved papers. Try again in a moment."}',
                                    b"application/json", [(b"retry-after", b"5")])
            if not scope.get("path", "").startswith("/static/"):
                return await _reply(send, 503, RESTORING_PAGE, b"text/html; charset=utf-8", [(b"retry-after", b"5")])
        return await self.inner(scope, receive, send)


async def _reply(send, status: int, body: bytes, ctype: bytes, extra: list) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", ctype), (b"content-length", str(len(body)).encode()),
                            (b"cache-control", b"no-store"), *extra]})
    await send({"type": "http.response.body", "body": body})


app.add_middleware(QuietShutdown)
app.add_middleware(Gate)                 # added last = runs first
WEB = ROOT / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")

PROGRESS: dict[str, dict] = {}
MAX_UPLOAD = 200 * 1024 * 1024


def _code_fingerprint() -> str:
    """Python code is loaded once when the server starts, but web/ files are re-read on every
    request - so after an update the page can look new while crops still use old code."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted((ROOT / "examocr").rglob("*.py")):
        h.update(f"{f.relative_to(ROOT)}:{f.stat().st_mtime_ns}".encode())
    return h.hexdigest()


STARTED_WITH = _code_fingerprint()


def _page() -> str:
    """index.html asking for app.js / styles.css WITH their version. /static is sent without
    cache rules, so a browser keeps an old app.js for hours: an old app.js with a new page
    stopped every upload, silently (it read a form field the page no longer has). A new
    version is a new address, so the browser loads it at once."""
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "styles.css"):
        html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={(WEB / name).stat().st_mtime_ns}"')
    return html


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(_page(), headers={"Cache-Control": "no-cache"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")


@app.get("/healthz", include_in_schema=False)
def healthz():
    """For the host's health check: no login needed, answers even while starting up."""
    return {"ok": True, "ready": READY.is_set()}


@app.get("/api/version")
def version():
    """stale = the code on disk changed since this server started: restart it.
    storage_error = saved papers could not be loaded from cloud storage (saving is off)."""
    from .. import cloud
    return {"stale": _code_fingerprint() != STARTED_WITH, "storage_error": cloud.error()}


@app.get("/api/reader")
def reader_status():
    """Fast reading: is a Mathpix key set, and this month's images / cost / limit (no key shown)."""
    from ..ingest import soffice
    from ..usage import status
    return {**status(), "word_upload": soffice() is not None}


@app.get("/api/exams")
def exams():
    return available_exams()


@app.get("/api/exams/{exam}")
def exam_info(exam: str):
    from ..config import exam_profile
    try:
        return exam_profile(exam)
    except ValueError:
        raise HTTPException(404, "unknown exam")


@app.post("/api/projects")
async def upload(file: UploadFile = File(...), exam: str = Form(...), mode: str = Form("manual")):
    """Every box of the paper is read by Mathpix."""
    name = Path(file.filename or "upload").name
    ext = Path(name).suffix.lower()
    if ext != ".pdf" and ext not in IMAGE_EXT and ext not in WORD_EXT:
        raise HTTPException(400, f"Unsupported file type {ext}. Upload a PDF, Word file or image.")
    if exam.upper() not in available_exams():
        raise HTTPException(400, f"Unknown exam {exam}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / name
        tmp.write_bytes(data)
        try:
            pr = pipeline.create_project(tmp, exam, mode)
        except ValueError as e:          # e.g. an unknown mode: a bad request, not a server crash
            raise HTTPException(400, str(e)) from None
    PROGRESS[pr.id] = {"message": "queued", "fraction": 0.0}

    def work():
        pipeline.run(pr.id, lambda m, f: PROGRESS.__setitem__(pr.id, {"message": m, "fraction": f}))

    threading.Thread(target=work, daemon=True).start()
    return {"id": pr.id}


@app.get("/api/projects")
def projects():
    return store.list_projects()


def _get(pid: str):
    try:
        return store.load(pid)
    except (FileNotFoundError, ValueError):
        raise HTTPException(404, "project not found")


@app.get("/api/projects/{pid}")
def project(pid: str):
    _get(pid)
    try:
        store.ensure_clean(pid)          # older projects: make the clean diagram copies once
    except Exception:
        pass
    pr = _get(pid)
    out = json.loads(pr.model_dump_json())
    out["progress"] = PROGRESS.get(pid, {"message": pr.status, "fraction": 1.0})
    from ..worker import pending
    out["reading_queue"] = pending(pid)      # boxes waiting / being read in the background
    return out


@app.get("/api/projects/{pid}/file/{rel:path}")
def project_file(pid: str, rel: str):
    base = store.project_dir(pid).resolve()
    path = (base / rel).resolve()
    if base not in path.parents or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


class TextEdit(BaseModel):
    text: str | None


class BoxIn(BaseModel):
    x0: int
    y0: int
    x1: int
    y1: int


class Fields(BaseModel):
    question_type: str | None = None
    q_no: int | None = None
    subject: str | None = None
    passage_id: str | None = None


class ManualCrop(BaseModel):
    page: int
    box: BoxIn
    kind: str = "question"
    parent_id: str | None = None
    q_no: int | None = None
    subject: str | None = None
    passage_id: str | None = None
    snap: bool = False       # the user's box is final; True fits it to the content (old behaviour)


def _wrap(fn, *a):
    try:
        return fn(*a)
    except KeyError:
        raise HTTPException(404, "question not found")
    except (ValueError, StopIteration) as e:
        raise HTTPException(400, str(e))


@app.post("/api/projects/{pid}/questions/{qid}/text")
def edit_text(pid: str, qid: str, body: TextEdit):
    return _wrap(store.edit_text, pid, qid, body.text)


@app.post("/api/projects/{pid}/questions/{qid}/fields")
def set_fields(pid: str, qid: str, body: Fields):
    return _wrap(store.set_fields, pid, qid, body.question_type, body.q_no, body.subject, body.passage_id)


@app.get("/api/question-types")
def question_types():
    from ..schemas import QuestionType
    return [t.value for t in QuestionType]


@app.post("/api/projects/{pid}/questions/{qid}/diagram")
async def edit_diagram(pid: str, qid: str, file: UploadFile = File(...)):
    return _wrap(store.edit_diagram, pid, qid, await file.read())


@app.post("/api/projects/{pid}/questions/{qid}/undo")
def undo(pid: str, qid: str):
    return _wrap(store.undo, pid, qid)


@app.post("/api/projects/{pid}/questions/{qid}/reset")
def reset(pid: str, qid: str):
    return _wrap(store.reset, pid, qid)


@app.post("/api/projects/{pid}/questions/{qid}/recrop")
def recrop(pid: str, qid: str, body: BoxIn, part: int = 0, snap: bool = False):
    return _wrap(store.recrop, pid, qid, Box(**body.model_dump()), part, snap, True)   # read in background


@app.delete("/api/projects/{pid}/questions/{qid}/parts/{index}")
def remove_part(pid: str, qid: str, index: int):
    return _wrap(store.remove_part, pid, qid, index)


@app.delete("/api/projects/{pid}/questions/{qid}")
def delete_question(pid: str, qid: str):
    _wrap(store.remove_question, pid, qid)
    return {"ok": True}


@app.post("/api/projects/{pid}/crops")
def manual_crop(pid: str, body: ManualCrop):
    return _wrap(store.add_manual_crop, pid, body.page, Box(**body.box.model_dump()), body.kind,
                 body.parent_id, body.q_no, body.subject, body.passage_id, body.snap, True)   # background


# ---------------------------------------------------------------- chemical structures
class StructureIn(BaseModel):
    molfile: str | None = None
    smiles: str | None = None


@app.post("/api/projects/{pid}/crops/{cid}/structure")
def set_structure(pid: str, cid: str, body: StructureIn):
    """Save a structure drawn in Ketcher (or an accepted suggestion) for a figure."""
    if not (body.molfile or body.smiles):
        raise HTTPException(400, "send a molfile or a SMILES")
    try:
        return store.set_structure(pid, cid, body.molfile, body.smiles)
    except KeyError:
        raise HTTPException(404, "figure not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/projects/{pid}/crops/{cid}/structure")
def clear_structure(pid: str, cid: str):
    try:
        return store.clear_structure(pid, cid)
    except KeyError:
        raise HTTPException(404, "figure not found")


@app.post("/api/projects/{pid}/crops/{cid}/recognise")
def recognise_structure(pid: str, cid: str):
    """Mathpix's reading of a structure drawing - a suggestion only (~1-3 s)."""
    try:
        return store.suggest_structure(pid, cid)
    except KeyError:
        raise HTTPException(404, "figure not found")
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/api/chem/3d")
def structure_3d(smiles: str):
    """3D coordinates (molfile) for the 3D viewer, made by RDKit."""
    from .. import chem
    try:
        return {"molblock": chem.to_3d_molblock(smiles)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/chem/check")
def check_smiles(smiles: str):
    """Is this a valid molecule? -> canonical SMILES (for the SMILES box)."""
    from .. import chem
    try:
        return {"smiles": chem.canonical_smiles(chem.mol_from(smiles=smiles))}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/projects/{pid}/verify")
def verify(pid: str):
    pr = _get(pid)
    pr.roundtrip = {"hash_errors": hash_check(pr), **roundtrip(pr)}
    store.save(pr)
    return pr.roundtrip


@app.get("/api/projects/{pid}/export")
def export(pid: str):
    pr = _get(pid)
    errors = hash_check(pr)
    if errors:
        raise HTTPException(409, {"error": "original crops changed - export blocked", "details": errors})
    base = store.project_dir(pid)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # PNGs are stored, not recompressed
        from ..export import MATHJAX_DIRS, MATHJAX_FILES, final_plain, final_text
        rows = []
        for q in pr.questions:
            row = json.loads(q.model_dump_json())
            row["final_latex"] = final_text(q)          # what to print: formulas as LaTeX
            row["final_text"] = final_plain(q)          # the same as plain text
            rows.append(row)
        z.writestr("questions.json", json.dumps(rows, indent=2, ensure_ascii=False))
        z.writestr("crops.json", json.dumps([json.loads(c.model_dump_json()) for c in pr.crops],
                                            indent=2, ensure_ascii=False))
        z.writestr("roundtrip.json", json.dumps(pr.roundtrip or {}, indent=2))
        # the finished questions: text with every diagram at its place
        z.writestr("questions.html", build_html(pr))
        docx = build_docx(pr, base)
        if docx:
            z.writestr("questions.docx", docx)
        mj = WEB / "vendor" / "mathjax"                 # so questions.html renders formulas offline
        for rel in MATHJAX_FILES:
            if (mj / rel).exists():
                z.write(mj / rel, f"vendor/mathjax/{rel}")
        for d in MATHJAX_DIRS:
            for f in (mj / d).glob("*") if (mj / d).exists() else []:
                z.write(f, f"vendor/mathjax/{d}/{f.name}")
        for folder in ("crops", "clean", "edits", "structures"):
            for f in (base / folder).glob("*.png") if (base / folder).exists() else []:
                z.write(f, f"{folder}/{f.name}")
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{pid}.zip"'})
