$LOG_DIRECTORY="../ai8x-training/logs/2025.11.10-194742"

$qatModel  = Join-Path $LOG_DIRECTORY "qat_best.pth.tar"
$bestModel = Join-Path $LOG_DIRECTORY "best.pth.tar"

if (Test-Path $qatModel) {
    Write-Host "Quantizing QAT-trained model..."
    $inputModel  = $qatModel
    $outputModel = Join-Path $LOG_DIRECTORY "qat_best-quantized.pth.tar"
}
elseif (Test-Path $bestModel) {
    Write-Host "QAT model not found — using best.pth.tar instead..."
    $inputModel  = $bestModel
    $outputModel = Join-Path $LOG_DIRECTORY "best-quantized.pth.tar"
}
else {
    Write-Host "Error: No checkpoint file found in $LOG_DIRECTORY"
    exit 1
}

python .\quantize.py "$inputModel" "$outputModel" --device MAX78000 -v
Write-Host "Quantization completed!"
$$