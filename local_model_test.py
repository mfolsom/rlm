"""
Example script for testing RLM with a local model (vLLM, Ollama, LM Studio, etc.)

Before running this:
1. Make sure your local model server is running
2. Update the base_url below to match your server (e.g., http://localhost:8000/v1 for vLLM)
3. Update the model_name to match your model
"""

from rlm import RLM
from rlm.logger import RLMLogger

# Configure your local model settings here
LOCAL_MODEL_CONFIG = {
    "base_url": "http://localhost:8000/v1",  # Change this to your local server URL
    "model_name": "gpt-oss",  # Change this to your model name
    "api_key": "dummy",  # Local models usually don't need a real API key
}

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
    print("\nTroubleshooting tips:")
    print("1. Is your local model server running?")
    print("2. Check the base_url matches your server")
    print("3. Verify the model_name is correct")
    print("4. Try testing the endpoint directly with curl:")
    print(f"   curl {LOCAL_MODEL_CONFIG['base_url']}/models")
