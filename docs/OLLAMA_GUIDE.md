# MacRAG with Ollama

This guide explains how to run MacRAG using Ollama's local LLMs (Llama 3.1 8B) and embeddings (mxbai-embed-large).

## Prerequisites

### 1. Install Ollama

Download and install Ollama from: https://ollama.ai/download

### 2. Pull Required Models

```bash
# Pull Llama 3.1 8B for generation
ollama pull llama3.1:8b

# Pull mxbai-embed-large for embeddings
ollama pull mxbai-embed-large
```

### 3. Start Ollama Server

```bash
ollama serve
```

The server will run on `http://localhost:11434` by default.

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Option 1: Full Pipeline (Recommended)

Run the complete evaluation pipeline:

```bash
cd src
python run_ollama_eval.py --dataset hotpotqa
```

This will:
1. Check Ollama server and models
2. Generate embedding index (if needed)
3. Run evaluation with Llama 3.1 8B
4. Display results

### Option 2: Step-by-Step

#### Step 1: Generate Index

```bash
cd src
python gen_index_ollama.py --dataset hotpotqa --chunk_size 200 --overlap_chunk_size 50
```

#### Step 2: Run Evaluation

```bash
python main_macrag.py \
    --dataset hotpotqa \
    --model llama3.1:8b \
    --top_k1 5 \
    --top_k2 3 \
    --r_path "processed/200_50_ollama_mxbai" \
    --emb_model_name "ollama:mxbai-embed-large" \
    --with_reranking 0 \
    --rb
```

### Option 3: PowerShell Script (Windows)

```powershell
.\scripts\run_ollama.ps1 -Dataset hotpotqa -Model "llama3.1:8b"
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_EMBED_MODEL` | Embedding model | `mxbai-embed-large` |

### Model Options

#### Generation Models
- `llama3.1:8b` - Llama 3.1 8B (default, ~4.7GB)
- `llama3.1:70b` - Llama 3.1 70B (~40GB)
- `mistral:7b` - Mistral 7B (~4.1GB)

#### Embedding Models
- `mxbai-embed-large` - High-quality embeddings (default)
- `nomic-embed-text` - Alternative embedding model

## Command Line Options

```bash
python run_ollama_eval.py \
    --dataset hotpotqa \           # Dataset: hotpotqa, 2wikimultihopqa, musique
    --model llama3.1:8b \          # Ollama model for generation
    --embed_model mxbai-embed-large \  # Ollama embedding model
    --chunk_size 200 \             # Chunk size for splitting documents
    --overlap_chunk_size 50 \      # Overlap between chunks
    --top_k1 5 \                   # Initial retrieval candidates
    --top_k2 3 \                   # Final candidates after reranking
    --skip_index \                 # Skip index generation (use existing)
    --rb \                         # Enable RAG-Base evaluation
    --rl \                         # Enable RAG-Long evaluation
    --ext \                        # Enable Extractor
    --fil \                        # Enable Filter
    --ext_fil                      # Enable Extractor & Filter
```

## File Structure

```
src/
├── utils/
│   ├── ollama_handler.py    # Ollama LLM inference
│   └── embeddings.py        # Embedding client (supports Ollama)
├── gen_index_ollama.py      # Generate index with Ollama embeddings
├── run_ollama_eval.py       # Complete evaluation pipeline
├── main_macrag.py           # Main evaluation script
└── api.py                   # API wrapper (supports Ollama)

scripts/
└── run_ollama.ps1           # PowerShell script for Windows

config/
└── config.yaml              # Configuration (includes Ollama settings)
```

## Troubleshooting

### Ollama not running
```
ERROR: Ollama server is not running!
```
**Solution:** Start Ollama with `ollama serve`

### Model not found
```
WARNING: Model 'llama3.1:8b' not found!
```
**Solution:** Pull the model with `ollama pull llama3.1:8b`

### Connection timeout
```
Could not connect to Ollama at http://localhost:11434
```
**Solution:** 
1. Check if Ollama is running
2. Check firewall settings
3. Try a different port with `OLLAMA_HOST=0.0.0.0:11434 ollama serve`

### Out of memory
```
Error: model requires more memory than available
```
**Solution:** 
- Use a smaller model (e.g., `llama3.1:8b` instead of `llama3.1:70b`)
- Close other applications
- Reduce batch size with `--batch_size 16`

## Performance Comparison

| Model | Context Length | Memory (VRAM) | Speed (tokens/s) |
|-------|----------------|---------------|------------------|
| llama3.1:8b | 128K | ~5GB | ~30-50 |
| llama3.1:70b | 128K | ~40GB | ~5-10 |
| mistral:7b | 32K | ~4GB | ~40-60 |

## Notes

- The embedding model `mxbai-embed-large` produces 1024-dimensional vectors
- Llama 3.1 8B supports a 128K context window
- Ollama runs entirely locally - no API keys required
- First run may take longer as models are loaded into memory
