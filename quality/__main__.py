"""Report signal, consistency and prosodic diagnostics for local speech."""

import argparse
import json
from pathlib import Path

from quality.report import report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "root", type=Path, help="Directory with luma/ and bento/ WAVs, or single WAV"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, help="Second WAV tree or human/private/manifest.jsonl"
    )
    p.add_argument("--split", default="calibration", help="Subset of manifest files")
    p.add_argument("--emotion", help="Optional emotion filter for manifest files")
    p.add_argument(
        "--acoustic-only",
        action="store_true",
        help="Skip all weight downloads and model inference",
    )
    args = p.parse_args()
    if args.out.suffix.lower() != ".json":
        p.error("Report path must end in .json")
    result = report(
        args.root, args.reference, args.split, args.emotion, not args.acoustic_only
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"{result['count']} files → {args.out}")
    for voice, data in result["voices"].items():
        print(
            voice,
            *(
                f"{k}={v['mean']:.3f}"
                for k, v in data["features"].items()
                if v is not None
            ),
        )


if __name__ == "__main__":
    main()
