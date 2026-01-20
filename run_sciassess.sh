#!/bin/bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

export PYTHONPATH="${SCRIPT_DIR}"
echo "PYTHONPATH set to ${PYTHONPATH}"
export USE_COT=1
MODEL="Qwen2.5-7B-Instruct"
rm ./SciAssess_library/tmp/scievalset/$MODEL*
rm -rf /mnt/innovator/code/wangcong/Evaluation/SciAssess/SciAssess_library/logs/eval_results/$MODEL
rm -rf /mnt/innovator/code/wangcong/Evaluation/SciAssess/SciAssess_library/logs/eval_records/$MODEL
set -e

scievalset "$MODEL" biology --registry_path "${SCRIPT_DIR}/sciassess/Registry"
scievalset "$MODEL" chemistry --registry_path "${SCRIPT_DIR}/sciassess/Registry"
scievalset "$MODEL" material --registry_path "${SCRIPT_DIR}/sciassess/Registry"
scievalset "$MODEL" medicine --registry_path "${SCRIPT_DIR}/sciassess/Registry"
python collect.py "$MODEL"
