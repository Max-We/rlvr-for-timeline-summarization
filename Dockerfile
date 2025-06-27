# 1. Use the official vLLM image with OpenAI API support as the base
FROM vllm/vllm-openai:v0.8.5

# 2. Set the working directory
WORKDIR /app

# Fix dependency bugs:
RUN apt-get update && apt-get install -y libxml-parser-perl && rm -rf /var/lib/apt/lists/*
RUN pip install --ignore-installed --upgrade blinker

# 3. Copy and install your application's specific dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN sed -i "s/res\.decode()/res.decode('latin-1')/g" /usr/local/lib/python3.12/dist-packages/vllm/third_party/pynvml.py
# RUN sed -i "s/res\.decode()/res.decode('utf-8')/g" /usr/local/lib/python3.12/dist-packages/vllm/third_party/pynvml.py

# Create a symlink so that 'python' can be used instead of 'python3'
RUN ln -s /usr/bin/python3 /usr/bin/python

# 4. Copy the rest of your application code and the new entrypoint script
COPY . .

# 5. Set the entrypoint to your custom script
ENTRYPOINT ["python3", "-u", "main.py"]

# Qwen2-0.5B    Qwen2.5-0.5B
# Qwen2-1.5B    Qwen2.5-1.5B
#               Qwen2.5-3B
CMD ["--model_name", "Qwen/Qwen2.5-0.5B-Instruct", "--dataset", "t17", "--question_exs"]