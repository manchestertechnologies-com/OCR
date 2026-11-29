"""A small server (Render free: 512 MB) must handle a whole paper: pages are made one at a time,
one paper is processed at a time, and the page checks do not copy the page into big arrays."""
import threading
import time
import weakref

import cv2
import numpy as np

from make_sample_paper import make


def _pdf(path, n):
    import pymupdf
    doc = pymupdf.open()
    for i in range(n):
        page = doc.new_page(width=300, height=420)
        page.insert_text((40, 60 + 20 * i), f"{i + 1}. Which of these is a vector?")
    doc.save(str(path))
    return path


def test_a_paper_is_turned_into_pages_one_at_a_time(tmp_data, tmp_path, monkeypatch):
    from examocr import ingest, pipeline
    n, pages = ingest.open_pages(_pdf(tmp_path / "paper.pdf", 4))
    assert n == 4 and not isinstance(pages, list)          # made when asked for, not all at once
    assert [p.shape for p in pages] == [p.shape for p in ingest.load_pages(tmp_path / "paper.pdf")]

    made: list[weakref.ref] = []
    alive_while_saving: list[int] = []

    def counting_open(src):
        total, it = ingest.open_pages(src)

        def gen():
            for img in it:
                made.append(weakref.ref(img))
                yield img
        return total, gen()

    real_save = pipeline.save_png

    def save(img, path, *a, **kw):
        alive_while_saving.append(sum(r() is not None for r in made))
        return real_save(img, path, *a, **kw)

    monkeypatch.setattr(pipeline, "open_pages", counting_open)
    monkeypatch.setattr(pipeline, "save_png", save)
    pr = pipeline.run(pipeline.create_project(tmp_path / "paper.pdf", "NEET").id)
    assert pr.status == "ready", pr.error
    assert len(pr.pages) == 4
    assert alive_while_saving == [1, 1, 1, 1]               # never more than the page being saved


def test_one_paper_is_processed_at_a_time(tmp_data, tmp_path, monkeypatch):
    from examocr import pipeline
    active, most = [0], [0]
    lock = threading.Lock()

    def slow_run(pr, progress):
        with lock:
            active[0] += 1
            most[0] = max(most[0], active[0])
        time.sleep(0.2)
        with lock:
            active[0] -= 1

    monkeypatch.setattr(pipeline, "_run", slow_run)
    ids = [pipeline.create_project(make(tmp_path / f"s{i}.png"), "NEET").id for i in range(3)]
    threads = [threading.Thread(target=pipeline.run, args=(pid,)) for pid in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most[0] == 1


def test_page_checks_give_the_same_scores_as_before(tmp_path):
    """blur_score / contrast now use 16-bit and OpenCV's masked mean: same numbers as the old
    float64 numpy version (stored in project.json and compared with the thresholds)."""
    from examocr.quality import blur_score, contrast, regional_blur

    def old_blur(g):
        lap = cv2.Laplacian(g, cv2.CV_64F)
        ink = g < 200
        if ink.sum() > 200:
            return float(lap[cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)].var())
        return float(lap.var())

    page = cv2.imread(str(make(tmp_path / "s.png")))
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    noisy = np.random.default_rng(1).integers(0, 256, (300, 200), dtype=np.uint8)
    for g in (gray, noisy, np.full((40, 40), 255, np.uint8)):
        assert abs(blur_score(g) - old_blur(g)) <= 1e-9 * max(1.0, old_blur(g))
        assert abs(contrast(g) - float(g.std())) <= 1e-9 * max(1.0, float(g.std()))
    h, w = gray.shape
    cell = gray[h // 4:h // 2, w // 4:w // 2]                 # regional_blur passes slices of the page
    assert abs(regional_blur(page)[1][1] - (old_blur(cell) if (cell < 200).sum() > 100 else -1.0)) < 1e-6
    assert blur_score(np.zeros((0, 0), np.uint8)) == 0.0
