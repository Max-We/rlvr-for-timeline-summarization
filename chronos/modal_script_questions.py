import argparse
import os

import modal

from config import DATA_DIR

N_GPU = 1
app = modal.App()
dockerfile_image = modal.Image.from_dockerfile("DockerfileModal", force_build=True)
vol = modal.Volume.from_name("chronos-volume")
vol_out = modal.Volume.from_name("chronos-volume-out-entities", create_if_missing=True)


@app.function(
    image=dockerfile_image,
    gpu=f"A100-80GB",
    volumes={DATA_DIR: vol.read_only(), "/output": vol_out},
    timeout=60*60*24,  # 24 hours
)
def run():
    print("Running modal script for question exampler")
    print(os.listdir(DATA_DIR))

    args = argparse.Namespace(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        dataset="entities",
        output_dir="/output",
    )

    import question_exampler
    question_exampler.main(args)
