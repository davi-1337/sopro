"""Frozen CPU diagnostics. No speech or embeddings are sent off the machine."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

CACHE = Path(__file__).resolve().parents[1] / "runs" / "quality"
HZ = 16000


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str

    def local(self, directory=CACHE):
        directory = Path(directory)
        path = directory / self.url.rsplit("/", 1)[1]

        def verify(file):
            with file.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != self.sha256:
                    raise ValueError(f"SHA-256 mismatch for {file.name}")

        if path.is_file():
            verify(path)
            return path
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as tmp:
            download = Path(tmp) / path.name
            run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--proto",
                    "=https",
                    self.url,
                    "-o",
                    str(download),
                ],
                check=True,
            )
            verify(download)
            download.replace(path)
        return path


DNS = Asset(
    "https://raw.githubusercontent.com/microsoft/DNS-Challenge/"
    "785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
    "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd",
)
SPEAKER = Asset(
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/"
    "f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
    "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
)


def session(asset):
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    config.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(asset.local()), sess_options=config, providers=["CPUExecutionProvider"]
    )


# Nonpersonalized, post-fit calibration from the DNS Challenge reference.
CALIBRATION = np.array(
    [
        [-0.08397278, 1.22083953, 0.00524390],
        [-0.13166888, 1.60915514, -0.39604546],
        [-0.06766283, 1.11546468, 0.04602535],
    ],
    dtype=np.float64,
).T


def dnsmos(net, x):
    """Evaluate 9.01-second windows at 16 kHz and average the calibrated scores."""
    if x.size == 0:
        raise ValueError("Empty input")
    required = 144160
    n = len(x)
    while len(x) < required:
        x = np.tile(x, 2)
    # Match dnsmos_local.py's hop-count convention (one-second stride).
    hops = int(len(x) // HZ - 9.01) + 1
    values = []
    a, b, c = CALIBRATION
    for i in range(hops):
        segment = x[i * HZ : i * HZ + required]
        pred = net.run(None, {"input_1": segment[None].astype(np.float32)})[0][0]
        values.append((a * pred + b) * pred + c)
    voice, noise, overall = np.mean(values, axis=0)
    return {
        "dns_sig": float(voice),
        "dns_bak": float(noise),
        "dns_ovrl": float(overall),
        "dns_repeated": n < required,
        "dns_windows": hops,
    }


def mel_filters():
    """Kaldi-style triangular bands, spaced in mel between 20 and 8000 Hz."""
    bins = np.log1p(np.fft.rfftfreq(512, 1 / HZ) / 700)
    edges = np.linspace(np.log1p(20 / 700), bins[-1], 82)
    step = edges[1] - edges[0]
    triangles = np.maximum(0, 1 - np.abs(bins[:, None] - edges[None, 1:-1]) / step)
    triangles[-1] = 0
    return triangles.astype(np.float32)


MEL = mel_filters()


def fbank(x):
    """WeSpeaker front-end. Hamming, 25 ms windows, 10 ms hops, utterance CMN."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].astype(np.float32)
    frames *= 32768
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    frames *= np.hamming(400).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, n=512)) ** 2
    log_mel = np.log(np.maximum(power @ MEL, np.finfo(np.float32).eps))
    return (log_mel - log_mel.mean(axis=0)).astype(np.float32)


def embedding(net, x):
    v = net.run(["embs"], {"feats": fbank(x)[None]})[0][0]
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Invalid speaker vector")
    return v / length
