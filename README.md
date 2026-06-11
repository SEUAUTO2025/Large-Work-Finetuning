# VisionVault CLIP Fine-tuning Workspace

This workspace fine-tunes CLIP for the VisionVault Agent retrieval task using Hugging Face's official `examples/pytorch/contrastive-image-text/run_clip.py` script.

The task is caption-level image-text contrastive tuning on COCO:

```text
image: COCO image
text:  one human-written COCO caption
loss:  CLIP-style image-text contrastive loss / InfoNCE
```

The OpenAI CLIP repository is useful for reference, but this workspace uses Hugging Face Transformers because `CLIPModel` and the official `run_clip.py` training script already support contrastive image-text training.

## Directory Layout

```text
data/                         dataset files only
  coco/
    train2017/
    val2017/
    annotations/
      captions_train2017.json
      captions_val2017.json
  pairs/
    coco_train_pairs.jsonl
    coco_val_pairs.jsonl
models/                       pretrained and fine-tuned CLIP weights
  openai/
    clip-vit-base-patch32/
    clip-vit-base-patch32-coco-infonce/
external/                     patched Hugging Face run_clip.py
configs/                      training config JSON
scripts/                      pair building, training, export helpers
outputs/                      optional logs and scratch outputs
```

Dataset files, model weights, generated pair files, and outputs are ignored by git. The patched `external/.../run_clip.py` script is kept in git.

## 1. Environment

```powershell
conda create -n clip-ft python=3.10 -y
conda activate clip-ft
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build if your server has NVIDIA GPUs.

## 2. Put Dataset Files Here

Expected COCO layout:

```text
data/coco/
  train2017/
  val2017/
  annotations/
    captions_train2017.json
    captions_val2017.json
```

Download:

- train2017: http://images.cocodataset.org/zips/train2017.zip
- val2017: http://images.cocodataset.org/zips/val2017.zip
- annotations: http://images.cocodataset.org/annotations/annotations_trainval2017.zip

## 3. Put Pretrained CLIP Here

If the server can access Hugging Face, you can keep the config value as `openai/clip-vit-base-patch32`.

If using local files, put them here:

```text
models/openai/clip-vit-base-patch32/
```

Expected files include:

```text
config.json
preprocessor_config.json
tokenizer_config.json
vocab.json
merges.txt
model.safetensors
```

## 4. Build COCO Image-Text Pairs

```powershell
.\scripts\build_pairs.ps1
```

This creates JSONL files with Hugging Face `run_clip.py` columns:

```json
{"image_path": ".../train2017/000000000009.jpg", "caption": "A dog sits on the grass.", "image_id": 9, "caption_id": 123}
```

Each COCO caption becomes an independent image-text sample. The training DataLoader uses an image-unique batch sampler, so different captions of the same image are spread across different batches instead of becoming false negatives in the same CLIP contrastive batch.

## 5. Hugging Face run_clip.py

This repository already includes the patched Hugging Face `run_clip.py` used by `scripts/train_with_hf_run_clip.ps1`.
Do not re-download it unless you intentionally want to discard the local `train_projection_only` patch.

Source: https://github.com/huggingface/transformers/tree/main/examples/pytorch/contrastive-image-text

## 6. Train

```powershell
.\scripts\train_with_hf_run_clip.ps1
```

The default config is:

```text
configs/train_clip_coco_infonce.json
```

Default output:

```text
models/openai/clip-vit-base-patch32-coco-infonce/
```

Tune these fields for your server:

```json
"per_device_train_batch_size": 32,
"gradient_accumulation_steps": 2,
"learning_rate": 0.000001,
"num_train_epochs": 3,
"fp16": true
```

The default config sets:

```json
"train_projection_only": true
```

With this option, the training script freezes all CLIP parameters except `visual_projection` and `text_projection`.

The default config also sets:

```json
"unique_image_batch_sampling": true,
"unique_image_sampler_seed": 20260601,
"caption_rounds_per_epoch": 5
```

With this option, each epoch has five caption rounds. In every round the sampler shuffles image IDs, then draws one caption sample per image ID. A batch therefore contains at most one caption for any image while still using the five COCO captions over the epoch.

After training finishes, the PowerShell script automatically runs:

```powershell
python scripts/plot_training_curves.py --config configs/train_clip_coco_infonce.json
```

The figure script reads `trainer_state.json`, `train_results.json`, and `eval_results.json` from `output_dir`, then writes publication-style diagnostics to:

```text
models/openai/clip-vit-base-patch32-coco-infonce/training_figures/
```

Generated files include:

```text
clip_training_diagnostics.svg
clip_training_diagnostics.pdf
clip_training_diagnostics.tiff
clip_training_diagnostics.png
clip_training_diagnostics_source_data.csv
clip_training_diagnostics_summary_metrics.json
```

## 7. Deploy Back to VisionVault

```powershell
.\scripts\export_to_visionvault.ps1
```

Then in the original VisionVault project, point CLIP to:

```text
backend/models/openai/clip-vit-base-patch32-coco-infonce/
```

After switching models, rebuild image embeddings:

```powershell
python scripts\build_index.py
python scripts\run_experiments.py --limit 80 --top-k 10
```

The old FAISS index cannot be reused because the fine-tuned image encoder changes the image embeddings.
