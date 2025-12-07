"""
Complete evaluation pipeline for MacRAG with Ollama.

This script handles the complete workflow:
1. Check Ollama server and required models
2. Generate embeddings index (if needed)
3. Run evaluation with Llama 3.1 8B
4. Display and save results

Usage:
    python run_ollama_eval.py --dataset hotpotqa
    python run_ollama_eval.py --dataset hotpotqa --skip_index  # Skip index generation
    python run_ollama_eval.py --dataset hotpotqa --model llama3.1:70b  # Use different model
"""

import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
import requests

# Add src to path
src_path = Path(__file__).parent
sys.path.insert(0, str(src_path))


def check_ollama_server(base_url="http://localhost:11434"):
    """Check if Ollama server is running and return available models."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            return True, models
        return False, []
    except Exception as e:
        return False, []


def pull_model(model_name, base_url="http://localhost:11434"):
    """Pull a model from Ollama registry."""
    print(f"\nPulling model: {model_name}")
    print("This may take a while for large models...")
    
    try:
        resp = requests.post(
            f"{base_url}/api/pull",
            json={"name": model_name},
            stream=True,
            timeout=1800  # 30 min timeout for large models
        )
        
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                if "status" in data:
                    status = data["status"]
                    if "completed" in data and "total" in data:
                        pct = (data["completed"] / data["total"]) * 100
                        print(f"\r  {status}: {pct:.1f}%", end="", flush=True)
                    else:
                        print(f"\r  {status}", end="", flush=True)
        
        print("\n  Model pulled successfully!")
        return True
    except Exception as e:
        print(f"\n  Error pulling model: {e}")
        return False


def check_required_models(required_models, base_url="http://localhost:11434"):
    """Check and optionally pull required models."""
    is_running, available = check_ollama_server(base_url)
    
    if not is_running:
        print("ERROR: Ollama server is not running!")
        print("Please start Ollama with: ollama serve")
        return False
    
    print(f"Ollama is running. Available models: {available}")
    
    missing = []
    for model in required_models:
        # Check for model with and without :latest suffix
        if model not in available and f"{model}:latest" not in available:
            # Also check without version tag
            base_model = model.split(":")[0]
            if not any(m.startswith(base_model) for m in available):
                missing.append(model)
    
    if missing:
        print(f"\nMissing required models: {missing}")
        for model in missing:
            response = input(f"Pull {model}? (y/n): ").strip().lower()
            if response == 'y':
                if not pull_model(model, base_url):
                    return False
            else:
                print(f"Model {model} is required. Exiting.")
                return False
    
    return True


def generate_index(args, project_root):
    """Generate embedding index using Ollama."""
    index_path = project_root / "data" / "corpus" / "processed" / f"{args.chunk_size}_{args.overlap_chunk_size}_ollama_mxbai" / args.dataset
    
    if index_path.exists() and (index_path / "vector.index").exists():
        print(f"\nIndex already exists at: {index_path}")
        response = input("Regenerate index? (y/n): ").strip().lower()
        if response != 'y':
            return str(index_path.parent.name)
    
    print("\nGenerating embedding index...")
    cmd = [
        sys.executable,
        str(src_path / "gen_index_ollama.py"),
        "--dataset", args.dataset,
        "--chunk_size", str(args.chunk_size),
        "--overlap_chunk_size", str(args.overlap_chunk_size),
        "--emb_model", args.embed_model,
        "--batch_size", str(args.batch_size),
    ]
    
    result = subprocess.run(cmd, cwd=str(src_path))
    if result.returncode != 0:
        print("Error generating index!")
        return None
    
    return f"{args.chunk_size}_{args.overlap_chunk_size}_ollama_mxbai"


def run_evaluation(args, project_root, r_path):
    """Run the main evaluation with Ollama LLM."""
    print(f"\n{'='*60}")
    print("Running Evaluation")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Index: {r_path}/{args.dataset}")
    print(f"{'='*60}\n")
    
    # Set environment variables
    os.environ["OLLAMA_BASE_URL"] = args.ollama_url
    os.environ["OLLAMA_EMBED_MODEL"] = args.embed_model
    
    # Build command
    cmd = [
        sys.executable,
        str(src_path / "main_macrag.py"),
        "--dataset", args.dataset,
        "--model", args.model,
        "--top_k1", str(args.top_k1),
        "--top_k2", str(args.top_k2),
        "--r_path", f"processed/{r_path}",
        "--emb_model_name", f"ollama:{args.embed_model}",
        "--with_reranking", str(args.with_reranking),
        "--upscaling", str(args.upscaling),
        "--chunk_ext", str(args.chunk_ext),
        "--prompt_version", str(args.prompt_version),
        "--version", args.version,
        "--rb",  # Enable RAG-Base evaluation
    ]
    
    # Add optional flags
    if args.rl:
        cmd.append("--rl")
    if args.ext:
        cmd.append("--ext")
    if args.fil:
        cmd.append("--fil")
    if args.ext_fil:
        cmd.append("--ext_fil")
    
    print(f"Running command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, cwd=str(src_path))
    return result.returncode == 0


def display_results(args, project_root):
    """Display evaluation results."""
    # Find the latest log directory
    log_base = project_root / "log"
    
    # Build expected log path pattern
    r_path = f"{args.chunk_size}_{args.overlap_chunk_size}_ollama_mxbai"
    
    # Look for results
    model_name = args.model.replace(":", "-")  # Sanitize model name for path
    
    # Try to find the eval results
    possible_paths = list(log_base.glob(f"*/{args.dataset}/**/eval_result.json"))
    
    if possible_paths:
        latest = max(possible_paths, key=lambda p: p.stat().st_mtime)
        print(f"\n{'='*60}")
        print("Evaluation Results")
        print(f"{'='*60}")
        
        with open(latest, "r") as f:
            results = json.load(f)
        
        print(f"\nResults from: {latest.parent}")
        print("\nF1 Scores:")
        for key, value in results.get("F1", {}).items():
            print(f"  {key}: {value:.4f}")
        
        print("\nDocument Lengths (avg):")
        for key, value in results.get("doc_len", {}).items():
            if value > 0:
                print(f"  {key}: {value:.1f}")
        
        print(f"\n{'='*60}")
    else:
        print("\nNo evaluation results found yet.")


def main():
    parser = argparse.ArgumentParser(description="Run MacRAG evaluation with Ollama")
    
    # Basic settings
    parser.add_argument("--dataset", type=str, default="hotpotqa",
                        choices=["hotpotqa", "2wikimultihopqa", "musique"])
    parser.add_argument("--model", type=str, default="llama3.1:8b",
                        help="Ollama model for generation")
    parser.add_argument("--embed_model", type=str, default="mxbai-embed-large",
                        help="Ollama embedding model")
    
    # Index settings
    parser.add_argument("--chunk_size", type=int, default=200)
    parser.add_argument("--overlap_chunk_size", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--skip_index", action="store_true",
                        help="Skip index generation")
    
    # Retrieval settings
    parser.add_argument("--top_k1", type=int, default=5)
    parser.add_argument("--top_k2", type=int, default=3)
    parser.add_argument("--with_reranking", type=int, default=0)
    parser.add_argument("--upscaling", type=int, default=1)
    parser.add_argument("--chunk_ext", type=int, default=0)
    
    # Evaluation modes
    parser.add_argument("--rl", action="store_true", help="Enable RAG-Long")
    parser.add_argument("--ext", action="store_true", help="Enable Extractor")
    parser.add_argument("--fil", action="store_true", help="Enable Filter")
    parser.add_argument("--ext_fil", action="store_true", help="Enable Extractor & Filter")
    
    # Other settings
    parser.add_argument("--prompt_version", type=int, default=1)
    parser.add_argument("--version", type=str, default="v1_ollama")
    parser.add_argument("--ollama_url", type=str, default="http://localhost:11434")
    
    args = parser.parse_args()
    
    project_root = Path(__file__).parent.parent
    
    print(f"\n{'='*60}")
    print("MacRAG Evaluation with Ollama")
    print(f"{'='*60}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {args.model}")
    print(f"Embedding: {args.embed_model}")
    print(f"Dataset: {args.dataset}")
    print(f"{'='*60}\n")
    
    # Step 1: Check Ollama and required models
    print("Step 1: Checking Ollama server and models...")
    required_models = [args.model, args.embed_model]
    if not check_required_models(required_models, args.ollama_url):
        return 1
    
    # Step 2: Generate index (if needed)
    if not args.skip_index:
        print("\nStep 2: Generating/checking embedding index...")
        r_path = generate_index(args, project_root)
        if r_path is None:
            return 1
    else:
        r_path = f"{args.chunk_size}_{args.overlap_chunk_size}_ollama_mxbai"
        print(f"\nStep 2: Skipping index generation (using: {r_path})")
    
    # Step 3: Run evaluation
    print("\nStep 3: Running evaluation...")
    success = run_evaluation(args, project_root, r_path)
    
    if not success:
        print("Evaluation failed!")
        return 1
    
    # Step 4: Display results
    display_results(args, project_root)
    
    print("\nEvaluation complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
