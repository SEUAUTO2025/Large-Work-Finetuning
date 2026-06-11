$ErrorActionPreference = "Stop"

if (-not (Test-Path "external/transformers/examples/pytorch/contrastive-image-text/run_clip.py")) {
  python scripts/fetch_hf_run_clip.py
}

python external/transformers/examples/pytorch/contrastive-image-text/run_clip.py configs/train_clip_coco_infonce.json

python scripts/plot_training_curves.py --config configs/train_clip_coco_infonce.json
