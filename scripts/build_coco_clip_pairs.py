from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

PROMPT_TEMPLATES = [
    "a photo of a {category}",
    "an image containing a {category}",
    "a {category} in the scene",
]


def load_categories(instances: dict) -> dict[int, str]:
    return {int(item["id"]): item["name"] for item in instances["categories"]}


def collect_image_categories(instances: dict) -> dict[int, set[int]]:
    mapping: dict[int, set[int]] = defaultdict(set)
    for annotation in instances["annotations"]:
        mapping[int(annotation["image_id"])].add(int(annotation["category_id"]))
    return mapping


def image_file_lookup(instances: dict) -> dict[int, str]:
    return {int(item["id"]): item["file_name"] for item in instances["images"]}


def build_pairs(
    instances_path: Path,
    image_dir: Path,
    output_path: Path,
    max_pairs: int | None = None,
    seed: int = 20260601,
    templates: list[str] | None = None,
) -> int:
    templates = templates or PROMPT_TEMPLATES
    instances = json.loads(instances_path.read_text(encoding="utf-8"))
    categories = load_categories(instances)
    image_categories = collect_image_categories(instances)
    files = image_file_lookup(instances)

    rows: list[dict[str, str]] = []
    for image_id, category_ids in image_categories.items():
        file_name = files.get(image_id)
        if not file_name:
            continue
        image_path = image_dir / file_name
        if not image_path.exists():
            continue
        for category_id in sorted(category_ids):
            category = categories[category_id]
            for template in templates:
                rows.append({"image_path": str(image_path.resolve()), "caption": template.format(category=category)})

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
    parser = argparse.ArgumentParser(description="Build COCO category prompt pairs for Hugging Face run_clip.py.")
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260601)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = build_pairs(
        instances_path=args.instances,
        image_dir=args.image_dir,
        output_path=args.output,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    print({"pairs": count, "output": str(args.output), "seed": args.seed})


if __name__ == "__main__":
    main()

