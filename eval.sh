# /bin/bash
source /mnt/innovator/miniconda3/etc/profile.d/conda.sh
conda activate sciasses
cd /mnt/innovator/code/wangcong/Evaluation/SciAssess

export HF_ENDPOINT="https://hf-mirror.com"
export HF_TOKEN=$HF_TOKEN
export HF_DATASETS_CACHE="/mnt/innovator/data/wangcong/.cache"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_ALLOW_CODE_EVAL="1"
export OPENAI_API_KEY="sk-123456"
export OPENAI_BASE_URL="http://0.0.0.0:23333/v1"
export ACCELERATE_USE_CPU=true
export TF_ENABLE_ONEDNN_OPTS=0
export EVALS_THREADS=256
export LOG_FILE="./log.txt"


#限制 OpenMP 线程为 1
export OMP_NUM_THREADS=1
# 限制 MKL 线程为 1
export MKL_NUM_THREADS=1
# 限制并行处理
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
ulimit -u 65535  # 增加最大进程/线程数
ulimit -n 65535  # 增加最大文件打开数

start_time=$(date +%s)
bash ./run_sciassess.sh 
# bash ./run_sciassess.sh > $LOG_FILE 2>&1
end_time=$(date +%s)
elapsed=$(( end_time - start_time ))
echo "Evaluation completed in $elapsed seconds."
