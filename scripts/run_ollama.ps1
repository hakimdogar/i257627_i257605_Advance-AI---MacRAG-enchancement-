# PowerShell script to run MacRAG with Ollama Llama 3.1 8B and mxbai-embed-large
# 
# Prerequisites:
# 1. Install Ollama: https://ollama.ai/download
# 2. Pull required models:
#    ollama pull llama3.1:8b
#    ollama pull mxbai-embed-large
# 3. Start Ollama server (if not already running):
#    ollama serve

param(
    [string]$Dataset = "hotpotqa",
    [int]$TopK1 = 5,
    [int]$TopK2 = 3,
    [string]$Model = "llama3.1:8b",
    [string]$RPath = "processed/200_2_2_e5"
)

# Set environment variables for Ollama
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_EMBED_MODEL = "mxbai-embed-large"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "MacRAG with Ollama" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Model: $Model" -ForegroundColor Green
Write-Host "Embedding: mxbai-embed-large (via Ollama)" -ForegroundColor Green
Write-Host "Dataset: $Dataset" -ForegroundColor Green
Write-Host "Top K1: $TopK1" -ForegroundColor Green
Write-Host "Top K2: $TopK2" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan

# Check if Ollama is running
try {
    $response = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get -ErrorAction Stop
    Write-Host "Ollama is running!" -ForegroundColor Green
    Write-Host "Available models:" -ForegroundColor Yellow
    $response.models | ForEach-Object { Write-Host "  - $($_.name)" -ForegroundColor Yellow }
} catch {
    Write-Host "ERROR: Ollama is not running!" -ForegroundColor Red
    Write-Host "Please start Ollama with: ollama serve" -ForegroundColor Red
    exit 1
}

# Navigate to src directory
Push-Location "$PSScriptRoot\..\src"

# Run the main script
Write-Host "`nStarting evaluation..." -ForegroundColor Cyan

python main_macrag.py `
    --dataset $Dataset `
    --model $Model `
    --top_k1 $TopK1 `
    --top_k2 $TopK2 `
    --rb `
    --r_path $RPath `
    --emb_model_name "ollama:mxbai-embed-large" `
    --with_reranking 0 `
    --upscaling 1 `
    --chunk_ext 1 `
    --prompt_version 1 `
    --version v1

Pop-Location

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Evaluation complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
