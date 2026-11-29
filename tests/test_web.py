"""The web page always runs the current app.js and styles.css."""
import re


def test_page_asks_for_the_current_script_and_styles(tmp_data):
    """/static is sent without cache rules, so browsers keep app.js for hours. An old app.js
    with a new page stopped every upload, silently (it read a form field the page no longer
    has). The page asks for app.js?v=<file version>: after an update that is a new address,
    which the browser has to load."""
    from fastapi.testclient import TestClient

    from examocr.api.app import WEB, app
    with TestClient(app) as c:
        r = c.get("/")
        assert r.headers["cache-control"] == "no-cache"
        for name in ("app.js", "styles.css"):
            v = re.search(rf'"/static/{re.escape(name)}\?v=(\d+)"', r.text)
            assert v, f"{name} is asked for without a version"
            assert int(v.group(1)) == (WEB / name).stat().st_mtime_ns
            assert c.get(f"/static/{name}?v={v.group(1)}").status_code == 200


def test_pages_are_shown_as_light_jpegs(tmp_data, tmp_path):
    """Online, every page as a 300-DPI PNG (~3.5 MB; the thumbnails too) made the Build page
    slow. The page shows a same-size JPEG, the thumbnails a 240-px copy; crops are still cut
    from the lossless PNG."""
    import shutil

    import cv2
    import numpy as np
    from fastapi.testclient import TestClient

    from examocr import pipeline, store
    from examocr.api.app import app
    from make_sample_paper import make
    pr = pipeline.run(pipeline.create_project(make(tmp_path / "s.png"), "NEET").id)
    pg = pr.pages[0]
    assert (store.project_dir(pr.id) / "views" / "page_001.jpg").is_file()      # made at upload
    with TestClient(app) as c:
        full = c.get(f"/api/projects/{pr.id}/view/1")
        assert full.headers["content-type"] == "image/jpeg" and "max-age" in full.headers["cache-control"]
        img = cv2.imdecode(np.frombuffer(full.content, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (pg.height, pg.width)          # same size: the boxes line up
        thumb = c.get(f"/api/projects/{pr.id}/view/1?thumb=1")
        assert cv2.imdecode(np.frombuffer(thumb.content, np.uint8), cv2.IMREAD_COLOR).shape[1] == 240
        assert c.get(f"/api/projects/{pr.id}/view/9").status_code == 404
        assert c.get("/api/projects/no..pe/view/1").status_code == 404
        shutil.rmtree(store.project_dir(pr.id) / "views")     # a paper uploaded before views existed
        assert c.get(f"/api/projects/{pr.id}/view/1?thumb=1").status_code == 200
        assert c.get(f"/api/projects/{pr.id}/view/1").status_code == 200
