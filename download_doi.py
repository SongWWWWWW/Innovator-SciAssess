import os
import requests
import time

# 配置路径
BASE_DIR = "./SciAssess_library/pdfs"
DOI_FILE = "doi.txt"
SI_DOI_FILE = "si_doi.txt"

# 伪装浏览器 Header
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

def create_dir():
    if not os.path.exists(BASE_DIR):
        os.makedirs(BASE_DIR)
        print(f"创建目录: {BASE_DIR}")

def download_pdf(doi, is_si=False):
    # 处理文件名：替换 / 为 _
    clean_doi = doi.strip().replace('/', '_')
    file_name = f"{clean_doi}_si.pdf" if is_si else f"{clean_doi}.pdf"
    save_path = os.path.join(BASE_DIR, file_name)

    if os.path.exists(save_path):
        print(f"[跳过] 文件已存在: {file_name}")
        return

    # 注意：直接访问 doi.org/doi 往往跳转到 HTML 页面而非 PDF
    # 这里是一个尝试性下载逻辑，如果文章是 Open Access，有时可以直接获取
    url = f"https://doi.org/{doi.strip()}"
    
    print(f"[正在处理] {doi} -> {file_name}")
    
    try:
        # 这里仅为逻辑展示。实际上，由于版权保护，大部分 DOI 无法通过 requests 直接下到 PDF
        # 你可能需要使用专门的库或者在校园网环境下解析具体的 PDF URL
        response = requests.get(url, headers=HEADERS, allow_redirects=True, timeout=15)
        
        if response.status_code == 200:
            # 检查返回的是否是 PDF
            if 'application/pdf' in response.headers.get('Content-Type', ''):
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                print(f"成功下载: {file_name}")
            else:
                print(f"无法直接下载: {doi} (返回了网页而非 PDF，可能需要机构权限或手动下载)")
        else:
            print(f"请求失败: {doi} (状态码: {response.status_code})")
            
    except Exception as e:
        print(f"报错: {doi}, 错误信息: {e}")

def main():
    create_dir()

    # 下载主文章
    if os.path.exists(DOI_FILE):
        with open(DOI_FILE, 'r') as f:
            dois = f.readlines()
            for doi in dois:
                if doi.strip():
                    download_pdf(doi.strip(), is_si=False)
                    time.sleep(1) # 稍微停顿，防止被封

    # 下载 Supporting Information
    if os.path.exists(SI_DOI_FILE):
        with open(SI_DOI_FILE, 'r') as f:
            si_dois = f.readlines()
            for doi in si_dois:
                if doi.strip():
                    download_pdf(doi.strip(), is_si=True)
                    time.sleep(1)

if __name__ == "__main__":
    main()