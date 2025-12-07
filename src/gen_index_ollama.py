"""
Generate index for MacRAG using Ollama embeddings (mxbai-embed-large).

This script creates vector indices using Ollama's mxbai-embed-large embedding model
instead of HuggingFace models, enabling fully local inference.

Usage:
    python gen_index_ollama.py --dataset hotpotqa --chunk_size 200 --overlap_chunk_size 50
"""

import json
import os
import time
import argparse
from tqdm import tqdm
import numpy as np
import faiss
from pathlib import Path

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from utils.embeddings import OllamaEmbeddingClient, get_embedding_client
from dotenv import load_dotenv

load_dotenv()


def read_json(json_file_path):
    """Read JSON file with multiple encoding fallbacks."""
    try:
        with open(json_file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except:
        with open(json_file_path, "r") as file:
            data = json.load(file)
    return data


def store_json(json_object, store_path):
    """Store JSON object to file."""
    with open(store_path, "w", encoding='utf-8') as fout:
        json.dump(json_object, fout, ensure_ascii=False)


def divide_into_parts(number, num_parts=100):
    """Split number into ranges for progress tracking."""
    step = max(1, number // num_parts)
    ranges = [(i * step, min((i + 1) * step, number)) for i in range(num_parts)]
    # Remove empty ranges
    ranges = [(start, end) for start, end in ranges if start < number]
    return ranges


def split_into_chunks(content, chunk_size, overlap_size):
    """
    Split content into overlapping chunks.
    Simple character-based splitting with overlap.
    """
    if len(content) <= chunk_size:
        return [content]
    
    chunks = []
    start = 0
    while start < len(content):
        end = start + chunk_size
        chunk = content[start:end]
        chunks.append(chunk)
        start = end - overlap_size
        if start >= len(content):
            break
    
    return chunks


def extract_title(text):
    """Extract title from passage text."""
    import re
    pattern = r'Passage \d+:\n(.*?)(?=\n)'
    matches = re.findall(pattern, text, re.DOTALL)
    return matches[0] if matches else "Unknown"


def generate_index_ollama(args):
    """
    Generate vector index using Ollama embeddings.
    
    Steps:
    1. Read raw documents
    2. Split into chunks
    3. Generate embeddings using Ollama mxbai-embed-large
    4. Create FAISS index
    5. Save chunks.json, id_to_rawid.json, vector.index
    """
    
    # Setup paths
    project_root = Path(__file__).parent.parent
    document_path = project_root / "data" / "corpus" / "raw" / f"{args.dataset}.json"
    
    # Output path includes model identifier
    emb_suffix = "ollama_mxbai"
    save_path = project_root / "data" / "corpus" / "processed" / f"{args.chunk_size}_{args.overlap_chunk_size}_{emb_suffix}" / args.dataset
    save_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("Generating Index with Ollama Embeddings")
    print(f"{'='*60}")
    print(f"Dataset: {args.dataset}")
    print(f"Document path: {document_path}")
    print(f"Output path: {save_path}")
    print(f"Chunk size: {args.chunk_size}")
    print(f"Overlap size: {args.overlap_chunk_size}")
    print(f"Embedding model: {args.emb_model}")
    print(f"{'='*60}\n")
    
    # 1. Read documents
    print("Step 1: Reading documents...")
    documents = read_json(str(document_path))
    print(f"  Loaded {len(documents)} documents")
    
    # 2. Split into chunks
    print("\nStep 2: Splitting documents into chunks...")
    chunks = []
    id_to_rawid = {}
    chunk_id = 0
    
    for idx, item in tqdm(enumerate(documents), total=len(documents), desc="  Processing"):
        content = item.get("paragraph_text") or item.get("ch_content") or ""
        if not content:
            continue
            
        doc_chunks = split_into_chunks(content, args.chunk_size, args.overlap_chunk_size)
        
        for chunk in doc_chunks:
            # Create chunk text (plain text format for LongRAG compatibility)
            chunk_text = chunk
            chunks.append(chunk_text)
            id_to_rawid[chunk_id] = idx
            chunk_id += 1
    
    print(f"  Created {len(chunks)} chunks from {len(documents)} documents")
    
    # 3. Save chunks.json
    print("\nStep 3: Saving chunks.json...")
    store_json(chunks, str(save_path / "chunks.json"))
    print(f"  Saved {len(chunks)} chunks")
    
    # 4. Save id_to_rawid.json
    print("\nStep 4: Saving id_to_rawid.json...")
    store_json(id_to_rawid, str(save_path / "id_to_rawid.json"))
    print(f"  Saved mapping for {len(id_to_rawid)} chunks")
    
    # 5. Generate embeddings using Ollama
    print(f"\nStep 5: Generating embeddings with {args.emb_model}...")
    
    # Initialize embedding client
    emb_client = get_embedding_client(f"ollama:{args.emb_model}")
    print(f"  Using embedding client: {type(emb_client).__name__}")
    
    # Generate embeddings in batches
    batch_size = args.batch_size
    all_embeddings = []
    
    for i in tqdm(range(0, len(chunks), batch_size), desc="  Embedding"):
        batch = chunks[i:i+batch_size]
        batch_emb = emb_client.encode(batch)
        all_embeddings.append(batch_emb)
    
    embeddings = np.vstack(all_embeddings)
    print(f"  Generated embeddings shape: {embeddings.shape}")
    
    # 6. Create FAISS index
    print("\nStep 6: Creating FAISS index...")
    dimension = embeddings.shape[1]
    print(f"  Embedding dimension: {dimension}")
    
    # Normalize embeddings for cosine similarity (using Inner Product)
    faiss.normalize_L2(embeddings)
    
    # Create index
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))
    
    # Save index
    index_path = str(save_path / "vector.index")
    faiss.write_index(index, index_path)
    print(f"  Saved FAISS index with {index.ntotal} vectors")
    
    print(f"\n{'='*60}")
    print("Index Generation Complete!")
    print(f"{'='*60}")
    print(f"Output files saved to: {save_path}")
    print(f"  - chunks.json ({len(chunks)} chunks)")
    print(f"  - id_to_rawid.json ({len(id_to_rawid)} mappings)")
    print(f"  - vector.index ({index.ntotal} vectors, dim={dimension})")
    print(f"{'='*60}\n")
    
    return str(save_path)


def verify_index(save_path, num_queries=3):
    """Verify the created index by running sample queries."""
    print("\nVerifying index...")
    
    save_path = Path(save_path)
    
    # Load data
    with open(save_path / "chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    index = faiss.read_index(str(save_path / "vector.index"))
    
    # Get embedding client
    emb_client = get_embedding_client("ollama:mxbai-embed-large")
    
    # Run sample queries
    sample_queries = [
        "What is the capital of France?",
        "Who invented the telephone?",
        "When did World War II end?"
    ][:num_queries]
    
    print(f"\nRunning {len(sample_queries)} sample queries...")
    for query in sample_queries:
        query_emb = emb_client.encode([query])
        faiss.normalize_L2(query_emb)
        
        D, I = index.search(query_emb.astype(np.float32), 3)
        
        print(f"\nQuery: '{query}'")
        print("Top 3 results:")
        for i, (dist, idx) in enumerate(zip(D[0], I[0])):
            chunk_preview = chunks[idx][:100] + "..." if len(chunks[idx]) > 100 else chunks[idx]
            print(f"  {i+1}. [Score: {dist:.4f}] {chunk_preview}")


def main():
    parser = argparse.ArgumentParser(description="Generate index using Ollama embeddings")
    parser.add_argument("--dataset", type=str, default="hotpotqa",
                        choices=["hotpotqa", "2wikimultihopqa", "musique"],
                        help="Dataset name")
    parser.add_argument("--chunk_size", type=int, default=200,
                        help="Chunk size in characters")
    parser.add_argument("--overlap_chunk_size", type=int, default=50,
                        help="Overlap size between chunks")
    parser.add_argument("--emb_model", type=str, default="mxbai-embed-large",
                        help="Ollama embedding model name")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for embedding generation")
    parser.add_argument("--verify", action="store_true",
                        help="Run verification queries after index creation")
    parser.add_argument("--ollama_url", type=str, default="http://localhost:11434",
                        help="Ollama server URL")
    
    args = parser.parse_args()
    
    # Set environment variable for Ollama URL
    os.environ["OLLAMA_BASE_URL"] = args.ollama_url
    
    # Check Ollama connectivity
    print("Checking Ollama server...")
    try:
        import requests
        resp = requests.get(f"{args.ollama_url}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            print(f"  Ollama is running. Available models: {models}")
            
            # Check if embedding model is available
            if args.emb_model not in models and f"{args.emb_model}:latest" not in models:
                print(f"\n  WARNING: Model '{args.emb_model}' not found!")
                print(f"  Run: ollama pull {args.emb_model}")
                return
        else:
            print(f"  Ollama returned status {resp.status_code}")
            return
    except Exception as e:
        print(f"  ERROR: Cannot connect to Ollama at {args.ollama_url}")
        print(f"  Error: {e}")
        print("  Please start Ollama with: ollama serve")
        return
    
    # Generate index
    save_path = generate_index_ollama(args)
    
    # Optionally verify
    if args.verify:
        verify_index(save_path)


if __name__ == "__main__":
    main()
