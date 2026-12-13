"""Run with uv run --no-project --with playwright python studio/check.py.

Optional screenshot from a real take. Append --wav take.wav --voice luma
--text 'Transcrição do áudio.' --out preview.png. Chrome must be installed.
"""

import argparse
import io
import math
import struct
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

STUDIO = Path(__file__).resolve().parent
FILES = {
    "/": STUDIO / "index.html",
    "/studio.css": STUDIO / "studio.css",
    "/studio.js": STUDIO / "studio.js",
    "/logo.png": STUDIO.parent / "docs/logo.png",
}


def tone():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", ""))
        audio.writeframes(
            b"".join(
                struct.pack("<h", int(20000 * math.sin(i * math.pi / 78)))
                for i in range(72000)
            )
        )
    return stream.getvalue()


def check(page, args):
    synthetic = tone()
    calls = []
    errors = []
    available = False

    def handle(route):
        path = route.request.url.removeprefix("http://localhost")
        if path == "/api/status":
            assert route.request.method == "GET"
            return route.fulfill(json={"expressivo": available})
        if path != "/api/speak":
            if path in FILES:
                return route.fulfill(path=FILES[path])
            return route.abort()
        assert route.request.method == "POST"
        calls.append(route.request.post_data_json)
        if len(calls) == 2:
            return route.fulfill(status=400, json={"error": "Falha no teste"})
        sample = args.wav.read_bytes() if args.wav and len(calls) == 5 else synthetic
        return route.fulfill(status=200, content_type="audio/wav", body=sample)

    page.set_default_timeout(8000)
    page.route("**/*", handle)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://localhost/")
    page.locator("#setup").wait_for()
    for model in ("expressivo", "conversa"):
        assert page.locator(f"input[value={model}]").is_disabled()
    page.locator("summary").click()
    page.get_by_text("uv run --extra expressivo python -m sopro studio").wait_for()
    assert (
        page.get_by_role("link", name="Teste às cegas").get_attribute("href")
        == "/ouvir"
    )
    available = True
    page.reload()
    for model in ("expressivo", "conversa"):
        page.locator(f"input[value={model}]:enabled").wait_for(state="attached")
    assert page.locator("#setup").is_hidden()
    assert page.locator("input[value=expressivo]").is_checked()
    page.locator("input[value=sopro]").check()
    for width, height in [(390, 844), (320, 640), (780, 980), (1366, 768), (1440, 900)]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")

    page.locator("input[value=bento]").check()
    page.locator("#speed").press("ArrowRight")
    page.locator("#script").fill("Oi, tudo bem?")
    page.keyboard.press("Control+Enter")
    page.locator("#play:enabled").wait_for()
    assert calls == [
        {
            "text": "Oi, tudo bem?",
            "voice": "bento",
            "speed": 1.05,
            "mode": "sopro",
            "emotion": "auto",
        }
    ]
    page.locator("#play").click()
    page.locator("#play.playing").wait_for()
    page.locator("#seek").click(position={"x": 240, "y": 3})
    page.locator("#play").click()
    assert page.locator("#audio").evaluate("a => a.paused && a.currentTime > 0.5")
    with page.expect_download() as info:
        page.locator("#download").click()
    assert info.value.suggested_filename == "sopro-bento.wav"
    page.locator("#render").click()
    page.get_by_text("Falha no teste").wait_for()
    assert page.locator("#play").is_enabled()
    page.on("dialog", lambda dialog: dialog.accept())
    page.locator("#clear").click()
    assert page.locator("#render").is_disabled()
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#script").fill("x" * 551)
    for model in ("conversa", "expressivo"):
        page.locator(f"input[value={model}]").check()
        assert page.locator("#script").get_attribute("maxlength") == "550"
        assert len(page.locator("#script").input_value()) == 551
        assert page.locator("#render").is_disabled()
        assert page.locator("#overflow").is_visible()
        assert model.capitalize() in page.locator("#overflow").text_content()
        assert page.get_by_text("Velocidade aproximada").is_visible()
    page.locator("#example").click()
    for mood in ("natural", "alegre", "calma", "surpresa", "triste", "empolgada"):
        page.locator(f"input[value={mood}]").check()
    page.locator("#render").click()
    page.get_by_text("Narração pronta para ouvir.").wait_for()
    assert calls[-1]["mode"] == "expressivo"
    assert calls[-1]["emotion"] == "empolgada"
    page.locator("input[value=conversa]").check()
    page.locator("#render").click()
    page.get_by_text("Narração pronta para ouvir.").wait_for()
    assert calls[-1]["mode"] == "conversa"
    assert calls[-1]["emotion"] == "empolgada"
    assert "Conversa" in page.locator("#take").text_content()
    page.locator("input[value=sopro]").check()
    assert page.get_by_text("Velocidade aproximada").count() == 0
    page.locator("input[value=auto]").check()
    assert page.locator("#script").get_attribute("maxlength") == "1800"
    page.set_viewport_size({"width": 1440, "height": 900})

    if args.wav:
        page.locator(f"input[value={args.voice}]").check()
        page.locator("#script").fill(args.text)
        page.locator("#speed").press("ArrowLeft")
        page.locator("#render").click()
        page.get_by_text("Narração pronta para ouvir.").wait_for()
        page.locator("#play:enabled").wait_for()
        page.locator("#seek").click(position={"x": 255, "y": 3})
        page.mouse.move(0, 0)
        page.screenshot(path=args.out, full_page=True)
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--voice", choices=["luma", "bento"])
    parser.add_argument("--out", type=Path, default=Path("preview.png"))
    args = parser.parse_args()
    if args.wav and not (args.text and args.voice):
        parser.error("Provide --text and --voice for the selected WAV.")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        check(browser.new_page(), args)
        browser.close()
        print("Sopro studio checks passed (mock server).")
