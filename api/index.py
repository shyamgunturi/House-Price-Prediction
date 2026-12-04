"""Vercel serverless entry point: exposes the Flask app defined in app.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app  # noqa: E402,F401  (Vercel looks for a WSGI app named `app`)
