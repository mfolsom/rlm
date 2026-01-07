"""
Example: Using RLM with Ollama on your local machine

This example shows how to use RLM with Ollama running locally.
Perfect for running on a laptop with GPU (like your 3080!).

Setup:
1. Install Ollama: https://ollama.ai
2. Pull a model: ollama pull llama3.1 (or gpt-oss)
3. Make sure Ollama is running: ollama serve
"""

from rlm import RLM
from rlm.logger import RLMLogger

# Set up logging to see what's happening
logger = RLMLogger(log_dir="./logs")

# Initialize RLM with Ollama
rlm = RLM(
    backend="vllm",  # Use "vllm" backend for any OpenAI-compatible API
    backend_kwargs={
        "base_url": "http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
        "model_name": "gpt-oss",  # Change to your model (llama3.1, mistral, etc.)
        "api_key": "dummy",  # Ollama doesn't need this, but the client expects it
    },
    environment="local",  # Run code execution locally
    environment_kwargs={},
    max_depth=3,  # Allow recursive calls up to depth 3
    logger=logger,
    verbose=True,  # Show detailed output
)

# Example 1: Simple computation
print("="*60)
print("Example 1: Computing powers of 2")
print("="*60)
result = rlm.completion("Print the first 10 powers of two, each on a newline.")
print(result.response)

# Example 2: More complex task requiring recursion
print("\n" + "="*60)
print("Example 2: Processing a list")
print("="*60)
result = rlm.completion("""
I have a list of numbers: [15, 23, 8, 42, 16, 4, 31].
Find all numbers divisible by 4 and compute their sum.
Show your work.
""")
print(result.response)

# Example 3: Using the REPL environment
print("\n" + "="*60)
print("Example 3: File processing task")
print("="*60)
result = rlm.completion("""
Generate a CSV file with 5 rows of sample data (name, age, city).
Then read it back and count how many people are over 30.
""")
print(result.response)

print("\n" + "="*60)
print("Usage Summary:")
print("="*60)
print(rlm.client.get_usage_summary())
