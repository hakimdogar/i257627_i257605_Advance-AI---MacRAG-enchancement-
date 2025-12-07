# Run remaining datasets for llama3.2:3b model
# Datasets: 2wikimultihopqa, musique
# Using paper reproduction parameters

$ErrorActionPreference = "Continue"

Write-Host "=============================================="
Write-Host "  LLaMA 3.2 3B (Q4) - Remaining Datasets"
Write-Host "=============================================="
Write-Host ""
Write-Host "Model: llama3.2:3b"
Write-Host "Parameters: top_k1=100, top_k2=7, with_reranking=1, upscaling=4"
Write-Host "Index: 200_2_2_e5"
Write-Host ""

# Change to src directory
Set-Location "D:\MS (AI)\Advance AI\AAI_MacRAG\src"

# Dataset 1: 2WikiMultiHopQA
Write-Host "=============================================="
Write-Host "  Starting: 2WikiMultiHopQA"
Write-Host "  Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=============================================="

python main_macrag.py `
    --temperature 0 `
    --model "llama3.2:3b" `
    --r_path "processed/200_2_2_e5" `
    --version llama32_3b `
    --dataset 2wikimultihopqa `
    --top_k1 100 `
    --top_k2 7 `
    --rb `
    --with_reranking 1 `
    --upscaling 4 `
    --chunk_ext 0 `
    --merge_version 0

Write-Host ""
Write-Host "=============================================="
Write-Host "  Completed: 2WikiMultiHopQA"
Write-Host "  Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=============================================="

# Wait 2 minutes between datasets
Write-Host ""
Write-Host "Waiting 2 minutes before next dataset..."
Write-Host ""
Start-Sleep -Seconds 120

# Dataset 2: MuSiQue
Write-Host "=============================================="
Write-Host "  Starting: MuSiQue"
Write-Host "  Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=============================================="

python main_macrag.py `
    --temperature 0 `
    --model "llama3.2:3b" `
    --r_path "processed/200_2_2_e5" `
    --version llama32_3b `
    --dataset musique `
    --top_k1 100 `
    --top_k2 7 `
    --rb `
    --with_reranking 1 `
    --upscaling 4 `
    --chunk_ext 0 `
    --merge_version 0

Write-Host ""
Write-Host "=============================================="
Write-Host "  Completed: MuSiQue"
Write-Host "  Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=============================================="

Write-Host ""
Write-Host "=============================================="
Write-Host "  ALL DATASETS COMPLETED!"
Write-Host "  Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "=============================================="
Write-Host ""
Write-Host "Results saved to:"
Write-Host "  - log/200_2_2_e5/2wikimultihopqa/llama3.2-3b/"
Write-Host "  - log/200_2_2_e5/musique/llama3.2-3b/"
