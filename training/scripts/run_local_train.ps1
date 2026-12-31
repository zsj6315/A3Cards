$ErrorActionPreference = "Stop"

$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root

Write-Host "[local-train] root=$root"
Write-Host "[local-train] GPU check"
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -c "import torch; free, total = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0); print('gpu_free_mb', round(free / 1048576)); print('gpu_total_mb', round(total / 1048576))"

$config = "training/configs/train.local.first.json"
if ($args.Count -ge 1) {
    $config = $args[0]
}
Write-Host "[local-train] config=$config"

$data = Join-Path $root "training/data/selfplay.jsonl"
if (-not (Test-Path $data)) {
    Write-Host "[local-train] generating self-play data"
    npm run selfplay -- --matches 20 --target 5 --max-rounds 8 --max-samples 5000 --out training/data/selfplay.jsonl
}

$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTHONUTF8 = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

Write-Host "[local-train] starting"
python -m training.a3_ai.train --config $config
