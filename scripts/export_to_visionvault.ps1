param(
  [string]$Target = "D:\Study_Data\DIP\Large-Work\backend\models\openai\clip-vit-base-patch32-coco-infonce"
)

$ErrorActionPreference = "Stop"
$Source = "models\openai\clip-vit-base-patch32-coco-infonce"

if (-not (Test-Path $Source)) {
  throw "Fine-tuned model not found: $Source"
}

New-Item -ItemType Directory -Force $Target | Out-Null
Copy-Item -Path "$Source\*" -Destination $Target -Recurse -Force
Write-Output "Copied fine-tuned CLIP model to $Target"

