from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def image_file_lookup(captions: dict) -> dict[int, str]:
    return {int(item["id"]): item["file_name"] for item in captions["images"]}


def build_pairs(
    captions_path: Path,
    image_dir: Path,
    output_path: Path,
    max_pairs: int | None = None,
    seed: int = 20260601,
) -> int:
    captions = json.loads(captions_path.read_text(encoding="utf-8-sig"))
    files = image_file_lookup(captions)

    rows: list[dict[str, str | int]] = []
    for annotation in captions["annotations"]:
        image_id = int(annotation["image_id"])
        file_name = files.get(image_id)
        if not file_name:
            continue
        image_path = image_dir / file_name
        if not image_path.exists():
            continue
        rows.append(
            {
                "image_path": str(image_path.resolve()),
                "caption": str(annotation["caption"]).strip(),
                "image_id": image_id,
                "caption_id": int(annotation.get("id", len(rows))),
            }
        )

    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_pairs is not None and max_pairs > 0:
        rows = rows[:max_pairs]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build COCO caption-image pairs for Hugging Face run_clip.py.")
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260601)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = build_pairs(
        captions_path=args.captions,
        image_dir=args.image_dir,
        output_path=args.output,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    print({"pairs": count, "output": str(args.output), "seed": args.seed})


if __name__ == "__main__":
    main()
