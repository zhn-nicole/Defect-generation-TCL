param(
    [Parameter(Mandatory = $true)]
    [string]$DataPath,
    [int]$MaxSteps = 6000,
    [string]$InitWord = "anomaly",
    [string]$LogRoot = "logs"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = "D:\ Anaconda\envs\video\python.exe"
$Checkpoint = Join-Path $ProjectRoot "models\ldm\text2img-large\model.ckpt"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "video environment Python was not found: $Python"
}
if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "LDM checkpoint was not found: $Checkpoint"
}
if (-not (Test-Path -LiteralPath $DataPath)) {
    throw "Dataset path was not found: $DataPath"
}

$env:CUDA_VISIBLE_DEVICES = "0"
$env:NO_ALBUMENTATIONS_UPDATE = "1"
Set-Location $ProjectRoot

& $Python main.py `
    --spatial_encoder_embedding `
    --low_vram `
    --data_enhance `
    --base `
        configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml `
        configs/latent-diffusion/anomalydiffusion-8gb.yaml `
    -t `
    --no-test True `
    --actual_resume $Checkpoint `
    -n anomaly-8gb `
    -l $LogRoot `
    --gpus "0," `
    --precision 16 `
    --accumulate_grad_batches 4 `
    --max_steps $MaxSteps `
    --scale_lr False `
    --init_word $InitWord `
    --mvtec_path (Resolve-Path -LiteralPath $DataPath).Path

if ($LASTEXITCODE -ne 0) {
    throw "Anomaly training failed with exit code $LASTEXITCODE"
}
