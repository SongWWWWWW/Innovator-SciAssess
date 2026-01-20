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


def extract_text(pdf_path, pdf_parser="fitz", add_page_num: bool = False) -> list[str]:
    texts = []
    if pdf_parser == 'pypdf':
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)

            # Iterate through each page and extract text
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text = page.extract_text()
                text = f"Page {page_num + 1}:\n{text}\n" if add_page_num else text + "\n"
                texts.append(text)
    elif pdf_parser == 'fitz':
        try:
            # doc 是上下文管理器
            with fitz.open(pdf_path) as doc:
                for i, page in enumerate(doc):
                    text = page.get_text()
                    content = f"Page {i + 1}:\n{text}\n" if add_page_num else text + "\n"
                    texts.append(content)
        except Exception as e:
            # 如果 PDF 损坏或无法读取，返回空
            return []
    return texts

def pdf_worker(doi: str, pdf_base_path: Path):
    clean_doi = doi.replace('/', '_')
    pdf_path = pdf_base_path / f"{clean_doi}.pdf"
    if not pdf_path.exists():
        pdf_path = pdf_base_path / f"{clean_doi}_si.pdf"
    
    if not pdf_path.exists():
        return doi, None

    # 调用快速提取函数
    full_text_pages = extract_text(str(pdf_path))
    return doi, full_text_pages if full_text_pages else None


def process_chart_qa_sample(samples_dict: Dict, pdf_dir: str, max_workers: int = None) -> Dict:
    pdf_base_path = Path(pdf_dir)
    if max_workers is None:
        max_workers = os.cpu_count()  # 默认为 CPU 核心数

    # 1. 汇总所有需要处理的 DOI
    doi_to_samples = defaultdict(list)
    for category, task_list in samples_dict.items():
        for task_entry in task_list:
            for task_name, task_samples in task_entry.items():
                if "qa" not in task_name and "extraction" not in task_name:
                    continue
                for sample in task_samples:
                    doi = sample.get('doi')
                    pages = sample.get('pages')
                    if doi and pages:
                        doi_to_samples[doi].append(sample)

    unique_dois = list(doi_to_samples.keys())
    total_dois = len(unique_dois)

    # 2. 使用多进程并行解析 PDF
    pdf_cache = {}
    print(f"使用 {max_workers} 个进程解析 {total_dois} 个 PDF...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交任务
        futures = {executor.submit(pdf_worker, doi, pdf_base_path): doi for doi in unique_dois}
        
        with tqdm(total=total_dois, desc="解析 PDF 进度") as pbar:
            for future in as_completed(futures):
                doi_res, full_text_pages = future.result()
                if full_text_pages:
                    pdf_cache[doi_res] = full_text_pages
                pbar.update(1)

    # 3. 回填数据（这是纯内存操作，单线程即可）
    def get_pdf_pages_num(pages) -> list:
        if pages[0] == pages[1]:
            return [pages[0]]
        elif pages[1] == -1:
            # 实际上 full_text_pages 的长度在回填时已知，可以按需截断
            return list(range(pages[0], pages[0] + 1)) 
        else:
            return list(range(pages[0], pages[1]))

    for doi, samples in tqdm(doi_to_samples.items(), desc="填充文本到样本"):
        full_text_pages = pdf_cache.get(doi)
        if not full_text_pages:
            continue
            
        for sample in samples:
            try:
                pages_range = sample.get('pages')
                page_indices = get_pdf_pages_num(pages_range)
                
                # 提取对应页码的内容
                context_chunks = []
                for p in page_indices:
                    if p < len(full_text_pages):
                        context_chunks.append(full_text_pages[p])
                
                context_text = "\n".join(context_chunks)
                
                if "input" in sample and context_text.strip():
                    for message in sample["input"]:
                        if message.get("role") == "user":
                            message["content"] += f"\n\n[Reference Text from PDF]:\n{context_text}"
                            print(context_text)
                            print("--------------------------")
            except Exception:
                continue

    return samples_dict


def get_pdf_pages_num(pages) -> int:
    if pages[0] == pages[1]:
        return [pages[0]]
    else:
        return list(range(pages[0], pages[0]+1))

def read_jsonl(file_path: str) -> Mapping[str, list]:
    with open(file_path, 'r') as f:
        data = [json.loads(line) for line in f]
    return data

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

def read_eval_yaml(file_dir: str, evals_detail_dir:str="/mnt/innovator/code/wangcong/Evaluation/SciAssess/sciassess/Registry/evals") -> Mapping[str, Any]:
    """
    task_yaml 格式: [{'biology': ['task1', 'task2']}, {'medicine': [...]}]
    返回值格式: {'biology': [{'task1': data}, {'task2': data}]}
    """
    task_yaml_files = Path(evals_detail_dir).glob("*.yaml")
    yaml_list = []
    file_path = Path(file_dir)
    task_set_yaml_files = file_path.glob("*.yaml")
    for file in task_set_yaml_files:
        with open(file, 'r') as f:
            data = yaml.safe_load(f)
        for key in data:
            if 'evals' in data[key]:
                for task in data[key]['evals']:
                    task_yaml = get_task_yaml(file.name, key, task_yaml_files)
                    print(task_yaml)

        yaml_list.append(data)
    return yaml_list

def get_task_yaml(task_set, task, yaml_files):
    if "chem" in task_set.lowwer():
        prefix = "CHEM"
    else:
        prefix = task_set[:3].upper()
    for file in yaml_files:
        if prefix + task in file.name:
            with open(file, 'r') as f:
                data = yaml.safe_load(f)
            return data
    raise ValueError(f"未找到任务 {task} 的 yaml 文件")
    

def completion(model_path, prompt:List[str], save_path: Optional[str] = None, log_num=None) -> List[str]:
    
    llm = LLM(
        model=model_path,
        tensor_parallel_size=8,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        max_model_len=16384,
        )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=16384,
    )   
    print("Prompt 0: ", prompt[0])
    print("Prompt 1/2: ", prompt[len(prompt)//2])
    print("Prompt -1: ", prompt[-1])
    response = llm.generate(prompt, sampling_params=sampling_params)
    result = []
    for r in response:
        result.append(r.outputs[0].text)
    # 根据log num重新组织结果
    if log_num is not None:
        organized_result = {}
        for category, task_logs in log_num.items():
            organized_result[category] = []
            for task_log in task_logs:
                for task_name, (start_idx, end_idx) in task_log.items():
                    task_results = result[start_idx:end_idx]
                    organized_result[category].append({task_name: task_results})
        
    with open(save_path, 'w') as f:
        f.write(json.dumps(organized_result, indent=4))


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
                    

if __name__ == "__main__":
    # tasks_yaml_path = "./sciassess/Registry/eval_sets"
    # eval_yaml_path = "./sciassess/Registry/evals"
    # data_dir = "./sciassess/Registry/data"
    # pdf_dir = "./SciAssess_library/pdfs"
    # save_processed_data_path = "./processed_data.json"
    # model_path = "/mnt/innovator/data/wangcong/model/cpt2hf/qwen3-30a3-base2"
    # model_output_path = "./model_output.json"
    # task_dict = read_yaml(tasks_yaml_path)
    # # print("start_read_data")
    # data_dict = read_data(data_dir, task_dict)
    # print("start_process_data")
    # processed_data_dict = process_chart_qa_sample(data_dict, pdf_dir)
    # with open(save_processed_data_path, 'w') as f:
    #     json.dump(processed_data_dict, f, indent=4)


    # with open(save_processed_data_path, 'r') as f:
    #     data = json.load(f)
    
    # data, log_num = collect_data(data)
    # log_results = completion(model_path, data, model_output_path, log_num)
    
    tasks_yaml_path = "./sciassess/Registry/eval_sets"

    read_eval_yaml(tasks_yaml_path)
