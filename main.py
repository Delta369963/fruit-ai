"""
Entry-point script to launch the Uvicorn server.

Usage:
    python main.py
    python main.py --host 0.0.0.0 --port 8080 --reload
"""

import argparse
import uvicorn
from backend.config import settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fruit AI Server")
    parser.add_argument("--host", default=settings.HOST, help="Bind host")
    parser.add_argument("--port", type=int, default=settings.PORT, help="Bind port")
    parser.add_argument("--reload", action="store_true", help="Enable hot-reload")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else 1,
        log_level="info",
    )
