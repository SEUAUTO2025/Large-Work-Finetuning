$ErrorActionPreference = "Stop"

python scripts/build_coco_clip_pairs.py `
  --instances data/coco/annotations/instances_train2017.json `
  --image-dir data/coco/train2017 `
  --output data/pairs/coco_train_pairs.jsonl `
  --seed 20260601

python scripts/build_coco_clip_pairs.py `
  --instances data/coco/annotations/instances_val2017.json `
  --image-dir data/coco/val2017 `
  --output data/pairs/coco_val_pairs.jsonl `
  --max-pairs 5000 `
  --seed 20260601

