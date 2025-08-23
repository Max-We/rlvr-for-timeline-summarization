import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

STAGE = 2
stage_suffix = "s" + str(STAGE)

trained_volume_name = "r1-volume-out-v5-" + stage_suffix

app = modal.App()
vol_in_base = modal.Volume.from_name("r1-volume-in")
vol_in_train = modal.Volume.from_name(trained_volume_name)
vol_out = modal.Volume.from_name(trained_volume_name + "-model", create_if_missing=True)


@app.function(
    image=modal.Image.debian_slim().pip_install("torch==2.5.1", "deepspeed", "transformers"),
    volumes={"/input_base": vol_in_base.read_only(), "/input_train": vol_in_train.read_only(), "/output": vol_out},
    timeout=60 * 60 * 24,  # 24 hours
)
def run():
    # This list will hold background processes for later cleanup
    background_processes = []

    def execute_command(command, is_background=False, log_file=None, cwd="/"):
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

    def copy_tokenizer_files():
        """Copy only tokenizer-related files that aren't saved by save_pretrained"""
        tokenizer_files = [
            'tokenizer.json',
            'tokenizer_config.json',
            'vocab.txt',
            'merges.txt',
            'special_tokens_map.json',
            'tokenizer.model',  # For SentencePiece tokenizers
        ]

        for file_name in tokenizer_files:
            src_path = f"{base_model_dir}/{file_name}"
            if os.path.exists(src_path):
                execute_command(f"cp {src_path} {output_model_dir}/")
                print(f"Copied {file_name}")

    def convert_deepspeed_checkpoint():
        """
        Convert DeepSpeed ZeRO Stage 3 checkpoint to HuggingFace format using the recommended approach.
        """
        print("🔄 Converting DeepSpeed checkpoint using HF recommended method...")


        try:
            # Import required modules
            import torch
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
            from transformers import AutoConfig, AutoModelForCausalLM

            # Get the state dict from DeepSpeed checkpoint
            print(f"   -> Loading state dict from checkpoint: {checkpoint_base_dir}")
            state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_base_dir)

            # Load the base model config to ensure compatibility
            print(f"   -> Loading model config from: {base_model_dir}")
            config = AutoConfig.from_pretrained(base_model_dir)

            # Create a model instance with the config (without loading weights)
            print("   -> Creating model instance...")
            model = AutoModelForCausalLM.from_config(config)

            # Load the converted state dict into the model
            print("   -> Loading converted state dict into model...")
            try:
                missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
                if missing_keys:
                    print(f"⚠️  Missing keys: {missing_keys[:5]}...")  # Show first 5
                if unexpected_keys:
                    print(f"⚠️  Unexpected keys: {unexpected_keys[:5]}...")  # Show first 5
            except RuntimeError as e:
                print(f"❌ State dict loading failed: {e}")
                return False

            # Save the model in HuggingFace format
            print(f"   -> Saving model to: {output_model_dir}")
            model.save_pretrained(output_model_dir)

            # Tokenizer
            copy_tokenizer_files()

            print("✅ DeepSpeed checkpoint conversion completed successfully!")

        except ImportError as e:
            print(f"❌ Import error: {e}")
            print("   -> Falling back to zero_to_fp32.py script method...")
            return False
        except Exception as e:
            print(f"❌ Error during conversion: {e}")
            print("   -> Falling back to zero_to_fp32.py script method...")
            return False

        return True

    print("Running modal script")

    # --- Configuration ---
    base_model_dir = "/input_base/model/Qwen2.5-7B"  # Qwen2.5-7B (watch out for the "-"), Qwen-2.5-7B-base-RAG-RL
    trained_model_name = base_model_dir.split("/")[-1] + "-trained" + "-" + stage_suffix

    checkpoint_base_dir = "/input_train/results/ckpts" + "/" + trained_model_name + "/" + "_actor"

    output_dir = "/output"
    output_model_dir = output_dir + "/" + trained_model_name

    try:
        print(f"Creating output directory: {output_model_dir}")
        Path(output_model_dir).mkdir(parents=True, exist_ok=True)

        success = convert_deepspeed_checkpoint()

        if success:
            print("✅ Model conversion and file copying completed successfully!")
        else:
            print("Error")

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
