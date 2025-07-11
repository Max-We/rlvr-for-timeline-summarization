# --- Argument Parsing ---
# Check if all required arguments are provided
if [ -z "$8" ]; then
  echo "❌ Error: Missing arguments."
  exit 1
fi

# Assign positional arguments to named variables for clarity
SAVE_MODEL_NAME="$1"
TOKENIZER_PATH="$2"
PORT="$3"
DATA_PATH="$4"
N_GPUS_REF=${5:-4}
N_GPUS_ACT=${6:-4}
TBS=${7:-256}
RBS=${8:-64}
N_SAMPLES=${9:-16}
ZERO_STAGE=${10:-2}
TENSOR_PARALLEL_SIZE=${11:-2}

# NODE_RANK=$1

# export TORCH_HOME=/opt/aps/workdir
export NUMEXPR_MAX_THREADS=128
export RAY_DEDUP_LOGS=0

# Your wandb token
#wandb_token=xxx
# sudo rm -rf ~/.netrc
#export WANDB_API_KEY=xxx

# Path of training data
#DATA_PATH=/opt/aps/workdir/sht-RAG_RL/datasets/rollout/rollout_10/not_rollout_with_idx.jsonl
# /home/songhuatong/OpenRLHF/data/demo_dataset
#
# Path of backbone model(DeepSeek-R1-Distill-Qwen-1.5B)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
EPISODE=10000
WARMUP=0.0
KL=0.0
LR=2e-6
MAX_LENGTH=29000
TEMP=1.0
GROUP_METHOD=normal

LOG_BASE=/output/logs

mkdir -p /output/results/$SAVE_MODEL_NAME
mkdir -p /output/results/ckpts
mkdir -p /output/results/$SAVE_MODEL_NAME/server
mkdir -p $LOG_BASE/server/

ray job submit --address="http://127.0.0.1:8267" \
   -- python3 -m openrlhf.cli.train_ppo_ray \
   --ref_num_nodes 1 \
   --ref_num_gpus_per_node $N_GPUS_REF \
   --actor_num_nodes 1 \
   --actor_num_gpus_per_node $N_GPUS_ACT \
   --vllm_num_engines 1 \
   --vllm_tensor_parallel_size $TENSOR_PARALLEL_SIZE \
   --colocate_actor_ref \
   --pretrain ${TOKENIZER_PATH} \
   --remote_rm_url http://localhost:${PORT}/get_reward \
   --save_path /opt/aps/workdir/sht-RAG_RL/results/ckpts/$SAVE_MODEL_NAME \
   --ckpt_path /opt/aps/workdir/sht-RAG_RL/results/ckpts/$SAVE_MODEL_NAME \
   --micro_train_batch_size 1 \
   --train_batch_size ${TBS} \
   --micro_rollout_batch_size 1 \
   --rollout_batch_size ${RBS} \
   --advantage_estimator reinforce_baseline \
   --max_samples 100000 \
   --max_epochs 1 \
   --num_episodes ${EPISODE} \
   --lr_warmup_ratio ${WARMUP} \
   --n_samples_per_prompt $N_SAMPLES \
   --prompt_max_len 1024 \
   --generate_max_len $MAX_LENGTH \
   --zero_stage $ZERO_STAGE \
   --bf16 \
   --load_checkpoint \
   --actor_learning_rate $LR \
   --critic_learning_rate 9e-6 \
   --init_kl_coef $KL \
   --prompt_data $DATA_PATH \
   --input_key question \
   --flash_attn \
   --gradient_checkpointing \
   --save_steps 20 \
   --vllm_sync_backend nccl \
   --max_ckpt_num 3 \
   --temperature $TEMP \
   --overlap_comm \
   --packing_samples \
   --use_wandb ${WANDB_API_KEY} \
   --wandb_run_name $SAVE_MODEL_NAME \
   # --apply_chat_template \
