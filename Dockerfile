# GENPREP exam question builder - the server image for Render (or any Docker host).
# Locally you don't need this: run  python -m examocr.cli serve  as before.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LibreOffice (no desktop parts) turns uploaded Word files into PDF; the fonts make those
# pages look like the original (Liberation ~ Arial/Times, Carlito ~ Calibri).
# libxrender1 / libxext6 / libglib2.0-0: needed by the RDKit and OpenCV packages.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libreoffice-writer-nogui \
        fonts-dejavu-core fonts-liberation2 fonts-crosextra-carlito \
        libxrender1 libxext6 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# MathJax, SmilesDrawer, 3Dmol and Ketcher into web/vendor (downloaded, not kept in git)
RUN python -m examocr.cli download-models

# Render sets PORT. One process: the app keeps work in progress in memory.
EXPOSE 10000
CMD ["sh", "-c", "exec python -m examocr.cli serve --host 0.0.0.0 --port ${PORT:-10000}"]
