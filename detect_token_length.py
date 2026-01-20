import os
from transformers import AutoTokenizer
import yaml
import json
from pathlib import Path
from typing import Mapping, Optional, Union, Any, List, Dict
import fitz
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from tqdm import tqdm
import PyPDF2
from vllm import LLM, SamplingParams
def read_jsonl(file_path: str) -> Mapping[str, list]:
    with open(file_path, 'r') as f:
        data = [json.loads(line) for line in f]
    return data

def statistics_token_len(prompts, model_path, chunk_size=100):
    """
    每 500 个 prompt 统计一次平均 Token 长度
    """
    print(f"正在从 {model_path} 加载分词器...")
    # trust_remote_code=True 用于处理一些特殊架构的模型（如 Qwen, InternLM 等）
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception as e:
        print(f"加载分词器失败: {e}")
        return

    total_prompts = len(prompts)
    print(f"共有 {total_prompts} 条数据，每 {chunk_size} 条进行一次统计：\n")
    print(f"{'批次':<10} | {'范围':<20} | {'平均长度':<10} | {'最大长度':<10}")
    print("-" * 60)

    all_stats = []

    for i in range(0, total_prompts, chunk_size):
        # 获取当前批次的 prompt
        chunk = prompts[i : i + chunk_size]
        
        # 批量编码（只获取 input_ids，不进行 padding）
        # 使用 fast tokenizer 会非常快
        tokenized_batch = tokenizer(chunk, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
        
        # 计算长度
        lengths = [len(tokens) for tokens in tokenized_batch]
        
        avg_len = sum(lengths) / len(lengths)
        max_len = max(lengths)
        
        batch_num = (i // chunk_size) + 1
        range_str = f"{i} - {min(i + chunk_size - 1, total_prompts - 1)}"
        
        print(f"{batch_num:<10} | {range_str:<20} | {avg_len:<10.2f} | {max_len:<10}")
        
        all_stats.append({
            "batch": batch_num,
            "avg": avg_len,
            "max": max_len,
            "lengths": lengths
        })

    # 最后打印一个全局平均值
    total_avg = sum([sum(s["lengths"]) for s in all_stats]) / total_prompts
    print("-" * 60)
    print(f"全局平均 Token 长度: {total_avg:.2f}")
    
    return all_stats

def collect_data(processed_data_dict: Dict[str, List[Dict[str, Any]]]):

    request = []
    log_num = {}
    for category, task_list in processed_data_dict.items():
        log_num[category] = []
        for task_entry in task_list:
            for task_name, task_samples in task_entry.items():
                start_idx = len(request)
                for sample in task_samples:
                    if "input" in sample:
                        prompt = sample["input"][0]["content"] + "\n" + sample["input"][1]["content"]
                        request.append(prompt)
                end_idx = len(request)
                log_num[category].append({task_name: [start_idx, end_idx]})
    
    return request, log_num
def read_data(file_dir: str, task_yaml: List[Dict[str, List[str]]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    task_yaml 格式: [{'biology': ['task1', 'task2']}, {'medicine': [...]}]
    返回值格式: {'biology': [{'task1': data}, {'task2': data}]}
    """
    data_dict = {}
    base_dir = Path(file_dir)

    for category_dict in task_yaml:
        for category, tasks in category_dict.items():
            data_dict[category] = []
            if "chem" in category.lower():
                prefix = "CHEM"
            else:
                prefix = category[:3].upper()
            
            for task in tasks:
                folder_name = f"{prefix}_{task}"
                data_path = base_dir / folder_name / "samples.jsonl"

                if data_path.exists():
                    data = read_jsonl(data_path)
                    data_dict[category].append({task: data})
                    print(f"成功读取: {folder_name}")
                else:
                    print(f"警告: 找不到文件 {data_path}")
                    
    return data_dict

def read_yaml(file_dir: str) -> Mapping[str, Any]:
    yaml_list = []
    file_path = Path(file_dir)
    yaml_files = file_path.glob("*.yaml")
    for file in yaml_files:
        with open(file, 'r') as f:
            data = yaml.safe_load(f)
        for key in data:
            if 'evals' in data[key]:
                data[key] = data[key]['evals']
        yaml_list.append(data)
    return yaml_list

# --- 使用示例 ---
if __name__ == "__main__":
    tasks_yaml_path = "./sciassess/Registry/eval_sets"
    eval_yaml_path = "./sciassess/Registry/evals"
    data_dir = "./sciassess/Registry/data"
    pdf_dir = "./SciAssess_library/pdfs"
    save_processed_data_path = "./processed_data.json"
    model_path = "/mnt/innovator/data/wangcong/model/cpt2hf/qwen3-30a3-base2"
    model_output_path = "./model_output.jsonl"
    task_dict = read_yaml(tasks_yaml_path)
    # print("start_read_data")
    data = read_data(data_dir, task_dict)
    # print("start_process_data")
    # processed_data_dict = process_chart_qa_sample(data_dict, pdf_dir)
    # with open(save_processed_data_path, 'w') as f:
    #     json.dump(processed_data_dict, f, indent=4)
    # with open(save_processed_data_path, 'r') as f:
    #     data = json.load(f)
    
    data, log_num = collect_data(data)

    # 替换为你的模型路径
    path_to_model = model_path
    
    if os.path.exists(path_to_model):
        statistics_token_len(data, path_to_model)
    else:
        print("请提供正确的 model_path")