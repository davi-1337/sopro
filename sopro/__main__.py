import argparse
from pathlib import Path
from time import perf_counter

from .emotion import EMOTIONS, MODES
from .engine import RATE, VOICES, Sopro, wav


def main():
    p = argparse.ArgumentParser(prog="sopro")
    p.add_argument("--model", type=Path, help="Grafo local treinado")
    cmd = p.add_subparsers(dest="cmd", required=True)
    say = cmd.add_parser("say", help="Gera um arquivo WAV")
    say.add_argument("text")
    say.add_argument("--out", type=Path, default=Path("sopro.wav"))
    say.add_argument("--voice", choices=VOICES, default="luma")
    say.add_argument("--speed", type=float, default=1.0)
    say.add_argument("--emotion", choices=("auto", *EMOTIONS), default="auto")
    say.add_argument("--mode", choices=MODES, default="sopro")
    studio = cmd.add_parser("studio", help="Inicia o estúdio local")
    studio.add_argument("--port", type=int, default=7860)
    opt = p.parse_args()
    engine = Sopro(opt.model)
    if opt.cmd == "studio":
        from .server import create_server

        with create_server(engine, opt.port) as server:
            print(f"Sopro • http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        start = perf_counter()
        try:
            x = engine.speak(opt.text, opt.voice, opt.speed, opt.emotion, opt.mode)
        except ValueError as e:
            p.error(str(e))
        elapsed = perf_counter() - start
        opt.out.parent.mkdir(exist_ok=True, parents=True)
        opt.out.write_bytes(wav(x))
        print(f"{opt.out} • {len(x) / RATE:.2f} s • RTF {elapsed * RATE / len(x):.3f}")


if __name__ == "__main__":
    main()
