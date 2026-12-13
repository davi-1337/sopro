"""Local human-versus-synthesis listening task, physically separate from the studio."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

from human.prepare import DATA, RATE, ROOT

TASK = DATA / "comparison"
PROJECT = ROOT.parent


def choose(rows):
    """Choose by predeclared text and human signal checks, before synthesis."""
    selected = []
    for voice in ("luma", "bento"):
        for emotion in ("natural", "alegre", "triste"):
            candidates = [
                row
                for row in rows
                if row["voice"] == voice
                and row["emotion"] == emotion
                and row["split"] == "test"
                and row["accepted"]
                and row["verification"] == "both"
            ]
            # Prefer unique lines, even speech levels above the noise floor and agreement of both recognizers.
            candidates.sort(
                key=lambda r: (
                    -min(40, r["contrast_db"]),
                    r["id"],
                )
            )
            seen = set()
            for row in candidates:
                if row["phrase"] not in seen:
                    selected.append(row)
                    seen.add(row["phrase"])
                if len(seen) == 2:
                    break
            if not seen:
                raise ValueError(f"Sem gravação válida para {voice} e {emotion}.")
    return selected


def harmonize(x):
    """Trim external silence symmetrically and normalize active level without compression."""
    x = np.asarray(x, np.float64).copy()
    if x.ndim != 1 or not np.isfinite(x).all() or x.size < RATE // 100:
        raise ValueError("Áudio inválido.")
    x -= np.mean(x)
    n = RATE // 100
    energy = np.mean(np.square(x[: len(x) // n * n].reshape(-1, n)), axis=1)
    active = np.flatnonzero(energy > max(np.quantile(energy, 0.9) * 1e-3, 1e-8))
    if not active.size:
        raise ValueError("Áudio sem região ativa.")
    x = x[active[0] * n : (active[-1] + 1) * n]
    x /= np.sqrt(energy[active].mean())
    fade = np.linspace(0.0, 1.0, RATE // 200)
    x[: len(fade)] *= fade
    x[-len(fade) :] *= fade[::-1]
    return np.pad(x, (RATE // 12, RATE // 8))


def encode_pair(real, synthetic):
    a, b = harmonize(real), harmonize(synthetic)
    # Same gain for both. The quieter target wins if the peaks constrain either.
    gain = min(10 ** (-22 / 20), 0.94 / max(np.abs(a).max(), np.abs(b).max()))

    def encode(x):
        f = io.BytesIO()
        sf.write(f, x * gain, RATE, format="WAV", subtype="PCM_16")
        return f.getvalue()

    return encode(a), encode(b)


def render(speak, mode):
    import secrets

    rows = [json.loads(s) for s in (DATA / "manifest.jsonl").read_text().splitlines()]
    selected = choose(rows)
    bank = TASK / mode
    bank.mkdir(parents=True, exist_ok=True)
    public = []
    key = {}
    for row in selected:
        real, sr = sf.read(PROJECT / row["wav"])
        if sr != RATE:
            raise ValueError("Frequência de amostragem incompatível.")
        generated = speak(
            row["text"], voice=row["voice"], emotion=row["emotion"], mode=mode
        )
        a, b = encode_pair(real, generated)
        first = secrets.choice(("a", "b"))
        tag = hashlib.sha256(first.encode() + a + b).hexdigest()[:20]
        files = {}
        for side in ("a", "b"):
            filename = tag + "-" + side + ".wav"
            (bank / filename).write_bytes(a if side == first else b)
            files[side] = "/audio/" + filename
        public.append(
            {
                "id": tag,
                "voice": "Voz feminina" if row["voice"] == "luma" else "Voz masculina",
                "text": row["text"],
                "emotion": row["emotion"],
                **files,
            }
        )
        key[tag] = {
            "recording": row["id"],
            "phrase": row["phrase"],
            "actor": row["actor"],
            "human": first,
        }
    (bank / "trials.json").write_text(json.dumps(public, ensure_ascii=False, indent=2))
    (bank / "key.json").write_text(json.dumps(key, indent=2))
    return bank


def page():
    source = (PROJECT / "listening/index.html").read_text()
    # Keep the tested transport, switch to a different forced-choice question.
    replacements = {
        "Compare duas leituras sintéticas da mesma frase às cegas. Se puder, use fones de ouvido e mantenha o volume constante.": "Uma leitura foi gravada por uma pessoa e a outra foi sintetizada. Use fones de ouvido e mantenha o volume constante.",
        "Qual leitura soa mais natural para essa emoção?": "Qual leitura foi gravada por uma pessoa?",
        '<button disabled value="tie">Empate</button>': "",
        "repeat(3, 1fr)": "repeat(2, 1fr)",
        '<a href="/">Voltar ao estúdio</a>': '<span class="local">Experimento local</span>',
        "De ouvido<span>.</span>": "Voz humana<span>?</span>",
        "</main>": "<p>Gravações do emoUERJ · Germano e colaboradores, 2021 · DOI 10.5281/zenodo.5427549 · CC BY 4.0 · Canais, bordas, nível e amostragem ajustados.</p></main>",
    }
    for old, new in replacements.items():
        if old not in source:
            raise RuntimeError(
                "A interface de escuta mudou. Reveja human.listen.page antes da coleta."
            )
        source = source.replace(old, new)
    return source.encode()


def serve(bank, port):
    public = json.loads((bank / "trials.json").read_text())
    routes = {
        "/": ("text/html; charset=utf-8", page()),
        "/listening/trials.json": (
            "application/json",
            (bank / "trials.json").read_bytes(),
        ),
        "/listening/test.js": (
            "application/javascript",
            (PROJECT / "listening/test.js").read_bytes(),
        ),
        "/logo.png": ("image/png", (PROJECT / "docs/logo.png").read_bytes()),
        "/studio.css": ("text/css", (PROJECT / "studio/studio.css").read_bytes()),
    }
    for row in public:
        for side in ("a", "b"):
            link = row[side]
            routes[link] = ("audio/wav", (bank / Path(link).name).read_bytes())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = routes.get(self.path)
            if not route:
                self.send_error(404)
                return
            mime, data = route
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Escuta local em http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def result(key, session):
    votes = session["trials"]
    if len(votes) != len(key) or {v["id"] for v in votes} != set(key):
        raise ValueError("A sessão não pertence a este conjunto ou está incompleta.")
    tally = Counter()
    for v in votes:
        if (
            v["vote"] not in ("A", "B")
            or set(v["presentation"]) != {"A", "B"}
            or sorted(v["presentation"].values())
            != [
                "a",
                "b",
            ]
        ):
            raise ValueError("Escolha inválida.")
        target = key[v["id"]]
        correct = target["human"] == v["presentation"][v["vote"]]
        tally["correct"] += int(correct)
        tally["total"] += 1
    return dict(tally, rate=tally["correct"] / len(key))


def report(bank, sessions):
    key = json.loads((bank / "key.json").read_text())
    results = [result(key, json.loads(f.read_text())) for f in sessions]
    print(
        json.dumps(
            {
                "listeners": len(results),
                "mean_identification": np.mean([r["rate"] for r in results]),
                "individual": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument(
        "--mode", choices=["sopro", "expressivo", "conversa"], default="sopro"
    )
    p.add_argument("--port", type=int, default=7861)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--render", action="store_true")
    group.add_argument("--report", type=Path, nargs="+")
    args = p.parse_args()
    folder = TASK / args.mode
    if args.report:
        report(folder, args.report)
    else:
        if args.render or not (folder / "key.json").exists():
            from sopro.engine import Sopro

            render(Sopro(args.model).speak, args.mode)
        serve(folder, args.port)
