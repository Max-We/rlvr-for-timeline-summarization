# 1. Use the official vLLM image with OpenAI API support as the base
FROM vllm/vllm-openai:v0.8.5

# 2. Set the working directory
WORKDIR /app

# 3. Copy and install your application's specific dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the rest of your application code and the new entrypoint script
COPY . .

# 5. Set the entrypoint to your custom script
ENTRYPOINT ["python3", "-u", "main.py"]

# Qwen2-0.5B    Qwen2.5-0.5B
# Qwen2-1.5B    Qwen2.5-1.5B
#               Qwen2.5-3B
CMD ["--model_name", "Qwen/Qwen2.5-1.5B-Instruct"]
