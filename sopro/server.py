"""Stateless studio, one serialized renderer, no public bind or stored messages."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from .engine import ROOT, wav

STATIC = {
    "/ouvir": ("listening/index.html", "text/html; charset=utf-8"),
    "/listening/test.js": ("listening/test.js", "text/javascript; charset=utf-8"),
    "/listening/trials.json": ("listening/trials.json", "application/json"),
    "/": ("studio/index.html", "text/html; charset=utf-8"),
    "/studio.js": ("studio/studio.js", "text/javascript; charset=utf-8"),
    "/studio.css": ("studio/studio.css", "text/css; charset=utf-8"),
    "/logo.png": ("docs/logo.png", "image/png"),
}


def create_server(engine, port):
    mutex = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def problem(self, msg, status=400):
            self.reply(json.dumps({"error": msg}).encode(), "application/json", status)

        def do_GET(self):
            if self.path == "/api/status":
                from importlib.util import find_spec

                return self.reply(
                    json.dumps(
                        {"expressivo": find_spec("mlx_audio") is not None}
                    ).encode(),
                    "application/json",
                )
            item = STATIC.get(self.path)
            if self.path.startswith("/listening/audio/"):
                for x in (ROOT / "listening/audio").glob("*.wav"):
                    if self.path == "/listening/audio/" + x.name:
                        return self.reply(x.read_bytes(), "audio/wav")
            if not item:
                return self.problem("Página desconhecida.", 404)
            self.reply((ROOT / item[0]).read_bytes(), item[1])

        def do_POST(self):
            if self.path != "/api/speak":
                return self.problem("Rota desconhecida.", 404)
            host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin", "http://" + host) != "http://" + host
            ):
                return self.problem("Use o endereço local do estúdio.", 403)
            if self.headers.get_content_type() != "application/json":
                return self.problem("Envie JSON.", 415)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 24000:
                    return self.problem("Tamanho inválido.", 413)
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    return self.problem("Envie um objeto JSON.")
                with mutex:
                    data = wav(
                        engine.speak(
                            body.get("text"),
                            body.get("voice", "luma"),
                            body.get("speed", 1.0),
                            body.get("emotion", "auto"),
                            body.get("mode", "sopro"),
                        )
                    )
            except (json.JSONDecodeError, UnicodeError):
                return self.problem("JSON inválido.")
            except ValueError as e:
                return self.problem(str(e))
            except Exception:  # noqa: BLE001 — isolate a failed native inference call
                return self.problem("Falha ao gerar áudio.", 500)
            self.reply(data, "audio/wav")

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
