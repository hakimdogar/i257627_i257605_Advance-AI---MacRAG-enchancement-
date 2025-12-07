"""
Ollama Handler for LLM inference using Ollama's local models.

This module provides a simple interface to interact with Ollama's local LLM models
like Llama 3.1, Mistral, etc.
"""

import os
import requests
import time
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# Default Ollama base URL (can be overridden via env var)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def get_ollama_response(
    prompt: str,
    model_name: str = "llama3.1:8b",
    temperature: float = 0.0,
    max_tokens: int = 512,
    system_prompt: Optional[str] = None,
    timeout: int = 120
) -> str:
    """
    Send a prompt to Ollama and get a response.
    
    Args:
        prompt: The user prompt to send
        model_name: Ollama model name (e.g., "llama3.1:8b", "mistral:7b")
        temperature: Sampling temperature (0.0 = deterministic)
        max_tokens: Maximum tokens to generate
        system_prompt: Optional system prompt
        timeout: Request timeout in seconds
        
    Returns:
        The generated text response, or empty string on error
    """
    url = f"{OLLAMA_BASE_URL}/api/chat"
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        
        # Extract the assistant's message content
        if "message" in data:
            message = data["message"]
            content = message.get("content", "")
            # For reasoning models like DeepSeek-R1, also check for thinking field
            # If content is empty but thinking exists, use thinking as fallback
            # We prefer content (final answer) over thinking (reasoning process)
            if content:
                return content
            # Fallback: if no content, check if there's a thinking field with the answer
            thinking = message.get("thinking", "")
            if thinking:
                # For reasoning models, return thinking content as fallback
                # This ensures we don't return empty string when model produced reasoning
                return thinking
            return content
        else:
            print(f"Unexpected Ollama response format: {data}")
            return ""
            
    except requests.exceptions.Timeout:
        print(f"Ollama request timed out after {timeout}s")
        return ""
    except requests.exceptions.ConnectionError:
        print(f"Could not connect to Ollama at {OLLAMA_BASE_URL}. Is Ollama running?")
        return ""
    except Exception as e:
        print(f"Error querying Ollama: {e}")
        time.sleep(1)
        return ""


def get_ollama_generate(
    prompt: str,
    model_name: str = "llama3.1:8b",
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout: int = 120
) -> str:
    """
    Alternative method using Ollama's /api/generate endpoint (non-chat).
    
    Args:
        prompt: The complete prompt to send
        model_name: Ollama model name
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        timeout: Request timeout in seconds
        
    Returns:
        The generated text response
    """
    url = f"{OLLAMA_BASE_URL}/api/generate"
    
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        }
    }
    
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        
        if "response" in data:
            return data["response"]
        else:
            print(f"Unexpected Ollama generate response format: {data}")
            return ""
            
    except Exception as e:
        print(f"Error with Ollama generate: {e}")
        return ""


def list_ollama_models() -> List[str]:
    """
    List available models in Ollama.
    
    Returns:
        List of model names available locally
    """
    url = f"{OLLAMA_BASE_URL}/api/tags"
    
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if "models" in data:
            return [model["name"] for model in data["models"]]
        return []
        
    except Exception as e:
        print(f"Error listing Ollama models: {e}")
        return []


def pull_ollama_model(model_name: str) -> bool:
    """
    Pull a model from Ollama registry.
    
    Args:
        model_name: Name of the model to pull (e.g., "llama3.1:8b")
        
    Returns:
        True if successful, False otherwise
    """
    url = f"{OLLAMA_BASE_URL}/api/pull"
    
    payload = {"name": model_name}
    
    try:
        print(f"Pulling model {model_name}... This may take a while.")
        response = requests.post(url, json=payload, timeout=600, stream=True)
        response.raise_for_status()
        
        # Stream the response to show progress
        for line in response.iter_lines():
            if line:
                print(".", end="", flush=True)
        print()  # Newline after dots
        
        print(f"Successfully pulled {model_name}")
        return True
        
    except Exception as e:
        print(f"Error pulling model {model_name}: {e}")
        return False


def check_ollama_health() -> bool:
    """
    Check if Ollama server is running and healthy.
    
    Returns:
        True if Ollama is running, False otherwise
    """
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


if __name__ == "__main__":
    print("Ollama Handler Test")
    print("=" * 50)
    
    # Check if Ollama is running
    if check_ollama_health():
        print(f"✓ Ollama is running at {OLLAMA_BASE_URL}")
        
        # List available models
        models = list_ollama_models()
        print(f"\nAvailable models: {models}")
        
        # Test with a simple prompt
        if models:
            test_model = models[0]
            print(f"\nTesting with model: {test_model}")
            response = get_ollama_response(
                prompt="Say hello in one sentence.",
                model_name=test_model,
                temperature=0
            )
            print(f"Response: {response}")
    else:
        print(f"✗ Ollama is not running at {OLLAMA_BASE_URL}")
        print("  Start Ollama with: ollama serve")
        print("\nTo use this project with Ollama:")
        print("  1. Install Ollama from https://ollama.ai/download")
        print("  2. Run: ollama serve")
        print("  3. Pull models: ollama pull llama3.1:8b && ollama pull mxbai-embed-large")
