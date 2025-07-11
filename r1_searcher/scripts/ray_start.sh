# # source /opt/aps/workdir/input/jiechen/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# conda activate openrlhf
N_GPUS=${1:-8}

HEAD_NODE_IP=127.0.0.1


ray start --head --node-ip-address ${HEAD_NODE_IP} --num-gpus $N_GPUS --port 8266 --dashboard-port 8267

