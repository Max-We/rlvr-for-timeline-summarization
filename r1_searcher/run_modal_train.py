import shutil
import subprocess
import sys
from pathlib import Path

import modal

GPU = "H200" # T4 L4 A10G L40S A100-40GB A100-80GB H200
N_GPU = 4
assert N_GPU >= 2, "You need at least 2 GPUs for this training script to run."

STAGE = 2
stage_suffix = "s" + str(STAGE)

app = modal.App()
vol_in = modal.Volume.from_name("r1-volume-in")
vol_out = modal.Volume.from_name(f"r1-volume-out-v6-{stage_suffix}", create_if_missing=True)

if STAGE == 2:
    vol_in_s1 = modal.Volume.from_name(f"r1-volume-out-s1")
    volumes = {
        "/input": vol_in.read_only(),
        "/input-s1": vol_in_s1.read_only(),
        "/output": vol_out,
    }
else:
    volumes = {
        "/input": vol_in.read_only(),
        "/output": vol_out,
    }

@app.function(
    image= modal.Image.from_registry("mw2000/r1-tls:latest", force_build=True), # force build as long as project files change else modal will use cached image
    gpu=f"{GPU}:{N_GPU}",
    volumes=volumes,
    timeout=60*60*24,  # 24 hours
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("wandb-secret"),
    ],
)
def run():
    """This script runs the full training pipeline inside a Modal container, managing background processes and logging."""
    # --- Setup Output Directory ---
    output_dir = Path("/output")

    # Ensure the output directory exists, creating it if necessary
    output_dir.mkdir(exist_ok=True)

    # # Clear the *contents* of the output directory for a clean run
    # print(f"Clearing contents of output directory: {output_dir}")
    # for item in output_dir.iterdir():
    #     if item.is_file() or item.is_symlink():
    #         item.unlink()
    #     elif item.is_dir():
    #         shutil.rmtree(item)

    # Create the necessary subdirectories
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    print(f"Ensured logs directory exists: {logs_dir}")

    # This list will hold background processes for later cleanup
    background_processes = []

    def execute_command(command, is_background=False, log_file=None, cwd="/app"):
        """
        Executes a shell command from a specified directory, streaming its output.

        Args:
            command (str): The command to execute.
            is_background (bool): If True, run the command in the background.
            log_file (str): Optional. File to log the command's output.
            cwd (str): The working directory from which to run the command.
        """
        print(f"🚀 Executing in '{cwd}': {command}")

        try:
            # For background processes, we start them and move on.
            if is_background:
                log_handle = open(log_file, 'w') if log_file else subprocess.DEVNULL
                process = subprocess.Popen(
                    command,
                    shell=True,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    cwd=cwd
                )
                background_processes.append(process)
                print(f"   -> Started background process with PID: {process.pid}")
                if log_file:
                    print(f"   -> Logging its output to {log_file}")
                return None  # Don't wait for background processes

            # For foreground processes, we stream their output to the console.
            process = subprocess.Popen(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='ignore',
                cwd=cwd
            )

            # Open log file if specified
            log_handle = open(log_file, 'w') if log_file else None
            if log_handle:
                print(f"   -> Logging output to {log_file}")

            # Read and print output line by line
            for line in iter(process.stdout.readline, ''):
                print(line, end='')  # Print to console in real-time
                if log_handle:
                    log_handle.write(line)  # Also write to the log file

            # Close resources
            process.stdout.close()
            if log_handle:
                log_handle.close()

            # Wait for the command to complete and get the exit code
            exit_code = process.wait()

            if exit_code != 0:
                print(f"\n❌ Command failed with exit code {exit_code}: {command}")
                sys.exit(1)

            print("\n   -> Command completed successfully.")
            return process

        except FileNotFoundError as e:
            print(f"❌ Error: Command not found in '{cwd}'. Is the script path correct and executable?")
            print(f"   Details: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"❌ An unexpected error occurred: {e}")
            sys.exit(1)


    print("Running modal script")

    # --- Configuration ---
    dataset = "entities" if STAGE == 2 else "wiki"
    rag_server_port = 5003
    reward_server_port = 1278

    # TODO: fix naming for first-runners
    if STAGE == 1:
        model_path_or_name = "/input/model/Qwen2.5-7B" # Qwen2.5-7B (watch out for the "-"), Qwen-2.5-7B-base-RAG-RL
        model_out_name = model_path_or_name.split("/")[-1] + "-trained"
    else:
        model_path_or_name = "/input-s1/results/ckpts/Qwen2.5-7B-trained"
        model_out_name = model_path_or_name.split("/")[-1] + "-s2"

    # Define log file paths
    rag_server_log_file = logs_dir / "rag_server.log"
    reward_server_log_file = logs_dir / "reward_server.log"
    training_log_file = logs_dir / "training_script.log"
    training_data_file = Path(f"/input/training_set/{dataset}_stage_{STAGE}_dataset.jsonl").resolve()

    # Training parameters (default)
    lr = 2e-6 # (2e-6)
    # |- Batch Sizes
    scale_factor = 2 # 1/2 GPUs used compared to the paper
    tbs = 256 // scale_factor # (256)
    rbs = 64 // scale_factor # (64)
    n_samples = 16 # (16)
    # |- GPUS
    n_gpu_act = N_GPU // 2 # (4)
    n_gpu_ref = N_GPU // 2 # (4)
    tensor_parallel_size = 2 # (2)
    zero_stage = 3 # (2)
    episodes = 3 if STAGE == 1 else 10 # (10000), s1 and s2 datasets have different cardinality
    assert n_gpu_act % tensor_parallel_size == 0

    print(f"Configuration summary: tbs={tbs}, rbs={rbs}, n_samples={n_samples}, n_gpu_act={n_gpu_act}, n_gpu_ref={n_gpu_ref}, tensor_parallel_size={tensor_parallel_size}, zero_stage={zero_stage}")
    try:
        # --- Step 1: Start Ray ---
        print("\n--- [Step 1/4] Starting Ray Cluster ---")
        execute_command(f"bash scripts/ray_start.sh {N_GPU}")

        # --- Step 2: Mount TLS Corpus ---
        print("\n--- [Step 2/4] Starting RAG Server (in background) ---")
        rag_command = f"python train/tls_corpus_load.py {dataset} {rag_server_port} 2"
        execute_command(rag_command, is_background=True, log_file=rag_server_log_file)

        # --- Step 3: Start Reward Server ---
        print("\n--- [Step 3/4] Starting Reward Server (in background) ---")
        reward_server_command = (
            f"python train/reward_server_qwen_zero_stage_{STAGE}.py "
            f"--data_path {training_data_file} "
            f"--reward_pretrain {model_path_or_name} "
            f"--log_file /output/logs/qwen_reward_server.jsonl "  # Specific log for this server
            f"--port {reward_server_port}"
        )
        execute_command(reward_server_command, is_background=True, log_file=reward_server_log_file)

        # --- Step 4: Run the Training Script ---
        print(f"\n--- [Step 4/4] Starting Main Training ---")
        print(f"   -> Live training output will be shown below.")
        training_command = (
            f"bash scripts/qwen_reinforce_plus_train.sh "
            f"{model_out_name} "
            f"{model_path_or_name} "
            f"{reward_server_port} "
            f"{training_data_file} "
            f"{n_gpu_ref} "
            f"{n_gpu_act} "
            f"{tbs} "
            f"{rbs} "
            f"{n_samples} "
            f"{zero_stage} "
            f"{tensor_parallel_size} "
            f"{episodes} "
            f"{lr}"
        )
        # This will now stream output to the console AND save it to the log file
        execute_command(training_command, log_file=training_log_file)

        print("\n✅ Training Pipeline Completed Successfully!")

    except SystemExit as e:
        print(f"\n🛑 Pipeline halted due to an error (Exit Code: {e.code}).")
    finally:
        # --- Cleanup ---
        print("\n--- [Cleanup] Terminating background processes... ---")
        for process in background_processes:
            if process.poll() is None:  # Check if the process is still running
                print(f"   -> Terminating process with PID: {process.pid}")
                process.terminate()
                try:
                    # Wait a bit for graceful termination
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print(f"   -> Process {process.pid} did not terminate gracefully, killing.")
                    process.kill()
        vol_out.commit()
        print("--- Cleanup Complete ---")
