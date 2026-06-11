from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


RUN_CLIP_URL = "https://raw.githubusercontent.com/huggingface/transformers/main/examples/pytorch/contrastive-image-text/run_clip.py"


def download_run_clip(output_path: Path, force: bool = False) -> Path:
    if output_path.exists() and not force:
        raise FileExistsError(f"{output_path} already exists. Pass --force to overwrite it.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RUN_CLIP_URL, output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Hugging Face official run_clip.py training script.")
    parser.add_argument("--output", type=Path, default=Path("external/transformers/examples/pytorch/contrastive-image-text/run_clip.py"))
    parser.add_argument("--force", action="store_true", help="Overwrite an existing run_clip.py.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = download_run_clip(args.output, force=args.force)
    print({"downloaded": str(path), "source": RUN_CLIP_URL})


if __name__ == "__main__":
    main()
