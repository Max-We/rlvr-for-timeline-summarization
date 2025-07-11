import os

import modal

app = modal.App()
vol_in = modal.Volume.from_name("r1-volume-in")
vol_out = modal.Volume.from_name("r1-volume-out")


@app.function(
    image=modal.Image.debian_slim().pip_install("huggingface_hub[cli]"),
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/input": vol_in, "/output": vol_out},
    timeout=60*60*24,  # 24 hours
)
def run():
    # set hf token env var
    # mkdir model
    os.makedirs("/input/model", exist_ok=True)

    # use huggingface
    qwen_cmd = "huggingface-cli download Qwen/Qwen2.5-7B --local-dir /input/model/Qwen2.5-7B"
    bge_cmd = "huggingface-cli download BAAI/bge-large-en-v1.5 --local-dir /input/model/bge-large-en-v1.5"

    print("Downloading Qwen3.5-7B model...")
    os.system(qwen_cmd)
    print("Downloading BGE model...")
    os.system(bge_cmd)
    print("Models downloaded successfully.")
