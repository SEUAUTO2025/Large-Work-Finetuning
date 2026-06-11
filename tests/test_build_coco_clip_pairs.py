import json
from pathlib import Path

from scripts.build_coco_clip_pairs import build_pairs


def write_instances(path: Path) -> None:
    payload = {
        "images": [{"id": 1, "file_name": "000000000001.jpg"}, {"id": 2, "file_name": "000000000002.jpg"}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "dog"}],
        "annotations": [
            {"image_id": 1, "category_id": 1},
            {"image_id": 1, "category_id": 2},
            {"image_id": 2, "category_id": 2},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_pairs_writes_image_text_jsonl(tmp_path: Path):
    image_dir = tmp_path / "train2017"
    image_dir.mkdir()
    (image_dir / "000000000001.jpg").write_bytes(b"fake")
    (image_dir / "000000000002.jpg").write_bytes(b"fake")
    instances_path = tmp_path / "instances_train2017.json"
    output_path = tmp_path / "pairs.jsonl"
    write_instances(instances_path)

    count = build_pairs(instances_path, image_dir, output_path, seed=20260601)

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert count == 9
    assert len(rows) == 9
    assert {"image_path", "caption"} == set(rows[0])
    assert any(row["caption"] == "a photo of a dog" for row in rows)


def test_build_pairs_is_reproducible_with_seed(tmp_path: Path):
    image_dir = tmp_path / "train2017"
    image_dir.mkdir()
    (image_dir / "000000000001.jpg").write_bytes(b"fake")
    (image_dir / "000000000002.jpg").write_bytes(b"fake")
    instances_path = tmp_path / "instances_train2017.json"
    write_instances(instances_path)

    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    build_pairs(instances_path, image_dir, first, max_pairs=4, seed=20260601)
    build_pairs(instances_path, image_dir, second, max_pairs=4, seed=20260601)

    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")

