import shutil
import subprocess
import sys
from pathlib import Path

import modal

GPU = "A100-80GB"  # T4 L4 A10G L40S A100-40GB A100-80GB H200
N_GPU = 1
STAGE = 2
stage_suffix = "s" + str(STAGE)

base_vol_name = "r1-volume-out-v6-" + stage_suffix

app = modal.App()

vol_data = modal.Volume.from_name("r1-volume-in")
# vol_model = modal.Volume.from_name(base_vol_name + "-model")
vol_model = modal.Volume.from_name(base_vol_name)
vol_out = modal.Volume.from_name(base_vol_name + "-eval", create_if_missing=True)
vol_out_s1 = modal.Volume.from_name(f"r1-volume-out-s1")


@app.function(image=modal.Image.from_registry("mw2000/r1-tls:latest", force_build=False),
    # force build as long as project files change else modal will use cached image
    gpu=f"{GPU}:{N_GPU}", volumes={"/input": vol_data.read_only(), "/model": vol_model.read_only(), "/output": vol_out, "/output-s1": vol_out_s1.read_only()},
    timeout=60 * 60 * 24,  # 24 hours
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("wandb-secret"), ], )
def run():
    """This evaluates a trained model on a specified dataset."""
    # --- Setup Output Directory ---
    output_dir = Path("/output")

    # Ensure the output directory exists, creating it if necessary
    output_dir.mkdir(exist_ok=True)

    # Clear the *contents* of the output directory for a clean run
    print(f"Clearing contents of output directory: {output_dir}")
    for item in output_dir.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)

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
                process = subprocess.Popen(command, shell=True, stdout=log_handle, stderr=subprocess.STDOUT, cwd=cwd)
                background_processes.append(process)
                print(f"   -> Started background process with PID: {process.pid}")
                if log_file:
                    print(f"   -> Logging its output to {log_file}")
                return None  # Don't wait for background processes

            # For foreground processes, we stream their output to the console.
            process = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding='utf-8', errors='ignore', cwd=cwd)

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
    dataset = "entities"  # t17, crisis, entities
    rag_server_port = 5003
    # model_path = "/model/Qwen2.5-7B" + "-trained" + "-" + stage_suffix # Qwen2.5-7B (watch out for the "-"), Qwen-2.5-7B-base-RAG-RL
    # model_path = "/model/results/ckpts/Qwen2.5-7B-trained-s2"  # uses the final episode output
    # model_path = "/input/model/Qwen2.5-7B-Instruct"  # uses base model
    model_path = "/output-s1/results/ckpts/Qwen2.5-7B-trained"


    # Define log file paths
    rag_server_log_file = logs_dir / "rag_server.log"
    eval_data_file = Path(f"/input/evaluation_set/{dataset}.jsonl").resolve()

    try:
        # --- Step 1: Mount TLS Corpus ---
        print("\n--- Starting RAG Server (in background) ---")
        rag_command = f"python train/tls_corpus_load.py {dataset} {rag_server_port} 0"
        execute_command(rag_command, is_background=True, log_file=rag_server_log_file)

        # --- Step 2: Start evaluation server ---
        print("\n--- Starting Evaluation ---")
        eval_command = f"python evaluation/eval_search_loacl.py --gpu_id 0 --temp 1.0 --port {rag_server_port} --prompt_type v0 --src_file {eval_data_file} --model_path {model_path} --gpu_memory_rate=0.8 --topk=6 --num_max_retrieve=15 --prompt_n=10"  # rag server needs 16GB vram so set gpu-memory-rate accordingly
        execute_command(eval_command)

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
