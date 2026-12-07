"""Minimal web server for the PenGPT frontend.

Serves the static files in ``web/`` and a small JSON API backed by the same
chat session as the command-line bot. Uses only the standard library.

Example:
    $ python -m pengpt.server --port 8000
"""
import argparse
import itertools
import json
import mimetypes
import os
import threading
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .chat import CKPT, PenGPT, Session
from .data import ROOT

WEB_DIR = os.path.join(ROOT, "web", "dist")
MAX_SESSIONS = 500
MAX_MESSAGE = 300
MAX_ITEMS = 40
_ids = itertools.count(1)


class App:
    """Holds the shared model and one chat session per browser.

    Args:
        ckpt_path: Path to the trained checkpoint.
    """

    def __init__(self, ckpt_path=CKPT):
        self.engine = PenGPT(ckpt_path)
        self.sessions = OrderedDict()
        self.lock = threading.Lock()

    def session(self, sid):
        """Returns the session for an id, creating it if needed.

        Old sessions are dropped once there are more than ``MAX_SESSIONS``.

        Args:
            sid: Session id sent by the browser.

        Returns:
            Tuple ``(sid, Session)``.
        """
        if not sid or sid not in self.sessions:
            sid = sid if sid and len(sid) <= 64 else uuid.uuid4().hex
            self.sessions[sid] = Session(self.engine, preview=False, autosave=False)
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        self.sessions.move_to_end(sid)
        return sid, self.sessions[sid]

    def chat(self, payload):
        """Handles one chat message.

        Args:
            payload: Decoded JSON with ``message`` and optional ``session``
                and ``temperature``.

        Returns:
            JSON-ready dict with the reply and the laid-out drawing.
        """
        message = str(payload.get("message", ""))[:MAX_MESSAGE]
        with self.lock:
            sid, s = self.session(payload.get("session"))
            try:
                self.engine.temperature = min(max(float(payload.get("temperature", 0.25)), 0.05), 1.0)
            except (TypeError, ValueError):
                self.engine.temperature = 0.25
            if message.strip().lower().startswith("/save"):
                reply = "Use the Download button to save the drawing."
            else:
                before = len(s.canvas.items)
                reply, _ = s.handle(message)
                if len(s.canvas.items) > MAX_ITEMS:
                    s.canvas.items = s.canvas.items[:before]
                    s.history = s.history[:-1] if s.history else s.history
                    reply = f"That's a lot of drawing! The canvas holds up to {MAX_ITEMS} things."
            return {"session": sid, "reply": reply, **drawing(s)}

    def info(self):
        """Returns static facts about the model for the page.

        Returns:
            JSON-ready dict.
        """
        params = sum(p.numel() for p in self.engine.model.parameters())
        return {"categories": self.engine.categories, "parameters": params,
                "temperature": 0.25}


def drawing(session):
    """Serializes a session's canvas for the browser.

    Args:
        session: A :class:`pengpt.chat.Session`.

    Returns:
        Dict with ``width``, ``height`` and ``items``; each item has a stable
        id, its kind, label and strokes as lists of rounded ``[x, y]`` points.
    """
    groups, w, h = session.canvas.layout_items()
    for it in session.canvas.items:
        if not hasattr(it, "uid"):
            it.uid = next(_ids)
    items = [{"id": it.uid, "kind": it.kind, "label": it.label,
              "strokes": [[[round(float(x), 1), round(float(y), 1)] for x, y in st] for st in g]}
             for it, g in zip(session.canvas.items, groups)]
    return {"width": w, "height": h, "items": items}


def make_handler(app):
    """Builds a request handler class bound to an :class:`App`.

    Args:
        app: The application instance.

    Returns:
        A ``BaseHTTPRequestHandler`` subclass.
    """

    class Handler(BaseHTTPRequestHandler):
        """Serves static files and the JSON API."""

        def send(self, code, body, ctype):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def json(self, code, obj):
            self.send(code, json.dumps(obj), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/info":
                return self.json(200, app.info())
            if path == "/healthz":
                return self.send(200, "ok", "text/plain")
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            full = os.path.realpath(os.path.join(WEB_DIR, rel))
            if not full.startswith(os.path.realpath(WEB_DIR) + os.sep) or not os.path.isfile(full):
                if not os.path.isdir(WEB_DIR):
                    return self.send(503, "Frontend not built. Run: cd web && npm run build", "text/plain")
                return self.send(404, "Not found", "text/plain")
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            with open(full, "rb") as f:
                self.send(200, f.read(), ctype)

        def do_POST(self):
            if self.path != "/api/chat":
                return self.send(404, "Not found", "text/plain")
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 10_000)
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError
            except ValueError:
                return self.json(400, {"error": "Invalid JSON"})
            self.json(200, app.chat(payload))

        def log_message(self, fmt, *args):
            pass

    return Handler


def main(argv=None):
    """Starts the web server.

    Args:
        argv: Optional argument list, for testing.
    """
    ap = argparse.ArgumentParser(description="Serve the PenGPT web app.")
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--ckpt", default=CKPT)
    args = ap.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(App(args.ckpt)))
    print(f"PenGPT is running at http://localhost:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
