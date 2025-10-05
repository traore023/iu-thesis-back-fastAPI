"""FastAPI entrypoint matching the Google Cloud deployment guide."""
from __future__ import annotations

import os

import uvicorn

from tumor_service.main import app


def start() -> None:
    """Launch uvicorn using environment-provided settings."""
    port = int(os.getenv("AIP_HTTP_PORT", "8080"))
    host = os.getenv("AIP_HTTP_HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start()
