import json
from pathlib import Path

from scripts.build_coco_clip_pairs import build_pairs


def write_captions(path: Path) -> None:
    payload = {
        "images": [{"id": 1, "file_name": "000000000001.jpg"}, {"id": 2, "file_name": "000000000002.jpg"}],
        "annotations": [
            {"id": 11, "image_id": 1, "caption": "A person walks a dog."},
            {"id": 12, "image_id": 1, "caption": "A dog is beside a person."},
            {"id": 21, "image_id": 2, "caption": "A dog sits on grass."},
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_pairs_writes_caption_jsonl_with_image_ids(tmp_path: Path):
    image_dir = tmp_path / "train2017"
    image_dir.mkdir()
    (image_dir / "000000000001.jpg").write_bytes(b"fake")
    (image_dir / "000000000002.jpg").write_bytes(b"fake")
    captions_path = tmp_path / "captions_train2017.json"
    output_path = tmp_path / "pairs.jsonl"
    write_captions(captions_path)

    count = build_pairs(captions_path, image_dir, output_path, seed=20260601)

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert count == 3
    assert len(rows) == 3
    assert {"image_path", "caption", "image_id", "caption_id"} == set(rows[0])
    assert any(row["caption"] == "A person walks a dog." and row["image_id"] == 1 for row in rows)


def test_build_pairs_is_reproducible_with_seed(tmp_path: Path):
    image_dir = tmp_path / "train2017"
    image_dir.mkdir()
    (image_dir / "000000000001.jpg").write_bytes(b"fake")
    (image_dir / "000000000002.jpg").write_bytes(b"fake")
    captions_path = tmp_path / "captions_train2017.json"
    write_captions(captions_path)

    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    build_pairs(captions_path, image_dir, first, max_pairs=2, seed=20260601)
    build_pairs(captions_path, image_dir, second, max_pairs=2, seed=20260601)

    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_build_pairs_accepts_utf8_bom_caption_json(tmp_path: Path):
    image_dir = tmp_path / "train2017"
    image_dir.mkdir()
    (image_dir / "000000000001.jpg").write_bytes(b"fake")
    captions_path = tmp_path / "captions_train2017.json"
    payload = {
        "images": [{"id": 1, "file_name": "000000000001.jpg"}],
        "annotations": [{"id": 11, "image_id": 1, "caption": "A caption with BOM."}],
    }
    captions_path.write_text(json.dumps(payload), encoding="utf-8-sig")
    output_path = tmp_path / "pairs.jsonl"

    count = build_pairs(captions_path, image_dir, output_path, seed=20260601)

    assert count == 1
