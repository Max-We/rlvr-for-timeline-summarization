import os

import modal

app = modal.App()
vol_in = modal.Volume.from_name("r1-volume-in")


@app.function(
    image=modal.Image.debian_slim().pip_install("huggingface_hub[cli]"),
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/input": vol_in},
    timeout=60*60*24,  # 24 hours
)
def run():
    # This script is used to download models from Huggingface to the input volume, saving time later during training.
    os.makedirs("/input/model", exist_ok=True)

    # use huggingface
    qwen_cmd = "huggingface-cli download Qwen/Qwen2.5-7B --local-dir /input/model/Qwen2.5-7B --local-dir-use-symlinks False"
    qwen_instr_cmd = "huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir /input/model/Qwen2.5-7B-Instruct --local-dir-use-symlinks False"
    bge_cmd = "huggingface-cli download BAAI/bge-large-en-v1.5 --local-dir /input/model/bge-large-en-v1.5 --local-dir-use-symlinks False"
    qwen_rag_cmd = "huggingface-cli download XXsongLALA/Qwen-2.5-7B-base-RAG-RL --local-dir /input/model/Qwen-2.5-7B-base-RAG-RL --local-dir-use-symlinks False"

    # Uncomment these depending on which model is missing in the volume:
    # print("Downloading Qwen2.5-7B model...")
    # os.system(qwen_cmd)
    print("Downloading Qwen2.5-7B-Instruct model...")
    os.system(qwen_instr_cmd)
    # print("Downloading BGE model...")
    # os.system(bge_cmd)
    # print("Downloading Qwen-2.5-7B-base-RAG-RL model...")
    # os.system(qwen_rag_cmd)
    # print("Models downloaded successfully.")
