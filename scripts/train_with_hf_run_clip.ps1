$ErrorActionPreference = "Stop"

if (-not (Test-Path "external/transformers/examples/pytorch/contrastive-image-text/run_clip.py")) {
  python scripts/fetch_hf_run_clip.py
  if ($LASTEXITCODE -ne 0) {
    throw "Failed to fetch run_clip.py with exit code $LASTEXITCODE"
  }
}

python external/transformers/examples/pytorch/contrastive-image-text/run_clip.py configs/train_clip_coco_infonce.json
if ($LASTEXITCODE -ne 0) {
  throw "CLIP training failed with exit code $LASTEXITCODE. Figure generation was skipped."
}

$config = Get-Content "configs/train_clip_coco_infonce.json" -Raw | ConvertFrom-Json
$trainerState = Join-Path $config.output_dir "trainer_state.json"
if (-not (Test-Path $trainerState)) {
  throw "CLIP training finished, but $trainerState was not found. Figure generation was skipped."
}

python scripts/plot_training_curves.py --config configs/train_clip_coco_infonce.json
if ($LASTEXITCODE -ne 0) {
  throw "Training figure generation failed with exit code $LASTEXITCODE"
}
