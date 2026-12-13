"""Fetch upstream research inputs. No network is needed by the trained renderer."""

import subprocess
import sys
from hashlib import file_digest
from pathlib import Path

HASHES = {
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
RUN = Path("runs")


def prepare():
    RUN.mkdir(exist_ok=True)
    for name, expected in HASHES.items():
        path = RUN / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "4", BASE + name, "-o", str(tmp)],
                check=True,
            )
            tmp.rename(path)
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch in {path}")


def fleurs():
    from huggingface_hub import hf_hub_download

    def fetch(file):
        path = RUN / Path(file).name
        if path.is_file() and (
            file.endswith(".tsv") or path.stat().st_size == 1805414677
        ):
            if file.endswith(".gz"):
                with path.open("rb") as f:
                    if (
                        file_digest(f, "sha256").hexdigest()
                        != "49c6a02a57576f99bd0e6e51aacebfdea9a0bd2cee146e5d20cdceac56e9be9e"
                    ):
                        raise ValueError("FLEURS checksum mismatch")
            return path
        return Path(
            hf_hub_download(
                "google/fleurs", "data/pt_br/" + file, revision=REV, repo_type="dataset"
            )
        )

    return fetch("train.tsv"), fetch("audio/train.tar.gz")


if __name__ == "__main__":
    prepare()
    if "--fleurs" in sys.argv:
        print(fleurs())
