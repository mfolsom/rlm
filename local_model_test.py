"""
Example script for testing RLM with Ollama

Before running this:
1. Make sure Ollama is running on your laptop: ollama serve
2. Update the model_name below to match your model
3. If running this in a container/remote environment, you may need to update base_url
"""

from rlm import RLM
from rlm.logger import RLMLogger

# Configure your Ollama settings here
LOCAL_MODEL_CONFIG = {
    "base_url": "http://localhost:11434/v1",  # Ollama's default OpenAI-compatible endpoint
    "model_name": "gpt-oss",  # Change this to your model name (e.g., llama3.1, mistral, etc.)
    "api_key": "dummy",  # Ollama doesn't need an API key
}

# If you're running this in Docker/remote and Ollama is on your host machine, try:
# "base_url": "http://host.docker.internal:11434/v1",  # For Docker Desktop
# OR use your laptop's local IP address (find with: ip addr show or ifconfig)

# Optional: Set up logging to debug issues
logger = RLMLogger(log_dir="./logs")

try:
    print("Initializing RLM with local model...")
    rlm = RLM(
        backend="vllm",  # Use "vllm" backend for local models
        backend_kwargs=LOCAL_MODEL_CONFIG,
        environment="local",
        environment_kwargs={},
        max_depth=1,
        logger=logger,
        verbose=True,  # Shows detailed output
    )

    print("\n" + "="*50)
    print("Testing simple completion...")
    print("="*50 + "\n")

    # Simple test
    result = rlm.completion("What is 2+2? Respond with just the number.")

    print("\n" + "="*50)
    print("Result:")
    print("="*50)
    print(result)

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTroubleshooting tips for Ollama:")
    print("1. Is Ollama running? Run: ollama serve")
    print("2. Check available models: ollama list")
    print("3. Pull gpt-oss if needed: ollama pull gpt-oss")
    print("4. Test the endpoint directly:")
    print(f"   curl http://localhost:11434/api/tags")
    print("5. If running in a container, you may need to use:")
    print("   - http://host.docker.internal:11434/v1 (Docker Desktop)")
    print("   - http://<your-laptop-ip>:11434/v1 (your actual IP)")
    print("\n6. Make sure Ollama is configured to accept connections:")
    print("   export OLLAMA_HOST=0.0.0.0:11434")
