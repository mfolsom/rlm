# Setting Up RLM with Local Models

This guide shows how to use RLM with different local model servers.

## Quick Start

The key is using `backend="vllm"` with a `base_url` pointing to your local server:

```python
from rlm import RLM

rlm = RLM(
    backend="vllm",
    backend_kwargs={
        "base_url": "http://localhost:8000/v1",
        "model_name": "your-model-name",
        "api_key": "dummy"  # Usually not needed for local
    },
    verbose=True
)

result = rlm.completion("Your prompt here")
print(result.response)
```

## Setup Examples by Provider

### 1. vLLM (Recommended)

**Start vLLM server:**
```bash
# Install vLLM
pip install vllm

# Start server with your model
vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8000
```

**RLM Configuration:**
```python
rlm = RLM(
    backend="vllm",
    backend_kwargs={
        "base_url": "http://localhost:8000/v1",
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "api_key": "dummy"
    }
)
```

### 2. Ollama

**Start Ollama:**
```bash
# Pull a model
ollama pull llama3.1

# Ollama serves on http://localhost:11434 by default
```

**RLM Configuration:**
```python
rlm = RLM(
    backend="vllm",  # Yes, use "vllm" even for Ollama!
    backend_kwargs={
        "base_url": "http://localhost:11434/v1",
        "model_name": "llama3.1",
        "api_key": "dummy"
    }
)
```

### 3. LM Studio

**LM Studio Setup:**
1. Open LM Studio
2. Load your model
3. Go to "Local Server" tab
4. Click "Start Server" (usually on port 1234)

**RLM Configuration:**
```python
rlm = RLM(
    backend="vllm",
    backend_kwargs={
        "base_url": "http://localhost:1234/v1",
        "model_name": "your-model-name",  # Check LM Studio for the exact name
        "api_key": "dummy"
    }
)
```

### 4. Text Generation WebUI (oobabooga)

**Enable OpenAI API extension:**
1. In WebUI, go to "Session" tab
2. Enable "openai" extension
3. Restart with `--extensions openai` flag

**RLM Configuration:**
```python
rlm = RLM(
    backend="vllm",
    backend_kwargs={
        "base_url": "http://localhost:5000/v1",
        "model_name": "your-model",
        "api_key": "dummy"
    }
)
```

## Testing Your Setup

### 1. Test the endpoint directly:
```bash
# List available models
curl http://localhost:8000/v1/models

# Test completion
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model-name",
    "messages": [{"role": "user", "content": "Say hello"}]
  }'
```

### 2. Use the test script:
```bash
python local_model_test.py
```

## Common Issues & Solutions

### Issue: "Connection refused"
- **Solution**: Make sure your model server is running
- Check with: `curl http://localhost:8000/v1/models`

### Issue: "Model not found"
- **Solution**: Verify the model name matches what's available
- For vLLM: Use the exact model path you started the server with
- For Ollama: Use the model name from `ollama list`

### Issue: "No usage data received"
Some local servers don't return token usage. The code will raise an error (see openai.py:104).

**Temporary workaround**: You might need to modify the client code to handle missing usage data gracefully.

### Issue: "Invalid response format"
- **Solution**: Ensure your server implements the OpenAI-compatible API
- Check the server logs for errors

## Need More Help?

1. Run with `verbose=True` to see detailed output
2. Check the logs in `./logs/` directory
3. Test your endpoint with `curl` first
4. Verify your model server is using OpenAI-compatible API format
