"""
信息检索系统配置文件
"""
import os
from pathlib import Path

_dotenv = Path(__file__).resolve().parent / ".env"
if _dotenv.exists():
    with open(_dotenv, 'r', encoding='utf-8') as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith('#') and '=' in _line:
                _k, _, _v = _line.partition('=')
                _k, _v = _k.strip(), _v.strip()
                if _k and _k not in os.environ:
                    os.environ[_k] = _v

BASE_DIR = str(Path(__file__).resolve().parent)
DATA_DIR = str(Path(BASE_DIR) / "data")
NOVELS_DIR = str(Path(DATA_DIR) / "novels")
INDEX_DIR = str(Path(DATA_DIR) / "index")
TEXTBOOKS_DIR = str(Path(DATA_DIR) / "textbooks")
CHINATEXTBOOK_DIR = str(Path(DATA_DIR) / "textbooks" / "ChinaTextbook")
PDF_TEXT_DIR = str(Path(DATA_DIR) / "textbooks" / "PDF_text")
PDF_PIC_DIR = str(Path(DATA_DIR) / "textbooks" / "PDF_pic")
PROCESSED_NOVELS_DIR = str(Path(DATA_DIR) / "processed" / "novels")

for d_name in [DATA_DIR, NOVELS_DIR, INDEX_DIR, TEXTBOOKS_DIR, PDF_TEXT_DIR, PDF_PIC_DIR, PROCESSED_NOVELS_DIR]:
    Path(d_name).mkdir(parents=True, exist_ok=True)

BM25_CONFIG = {
    "k1": 1.5,
    "b": 0.75,
}

RETRIEVAL_CONFIG = {
    "default_top_k": 5,
    "chunk_size": 500,
    "chunk_overlap": 50,
}

TENCENT_CONFIG = {
    "secret_id": os.environ.get("TENCENT_SECRET_ID", ""),
    "secret_key": os.environ.get("TENCENT_SECRET_KEY", ""),
    "region": os.environ.get("TENCENT_REGION", "ap-guangzhou"),
    "embedding_model": "hunyuan-embedding",
    "chat_model": "hunyuan-lite",
}

DEEPSEEK_CONFIG = {
    "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
    "base_url": "https://api.deepseek.com",
    "chat_model": "deepseek-chat",
}

SILICONFLOW_CONFIG = {
    "api_key": os.environ.get("SILICONFLOW_API_KEY", ""),
    "base_url": "https://api.siliconflow.cn/v1",
    "vl_model": "Qwen/Qwen3-VL-8B-Instruct",
    "detail": "low",
}

STREAMLIT_CONFIG = {
    "page_title": "智能信息检索系统",
    "page_icon": "📚",
    "layout": "wide",
}

RAG_CONFIG = {
    "max_context_chunks": 8,
    "max_context_chars": 6000,
    "temperature": 0.7,
    "max_tokens": 2048,
    "system_prompt": """你是一个专业的中文文学与知识问答助手。基于检索到的参考资料，为用户提供准确、详尽的回答。

要求：
1. 严格基于提供的参考资料进行回答，不要编造内容
2. 如果参考资料不足以回答问题，请如实说明
3. 回答时引用具体的来源文献
4. 使用清晰、专业的语言表达
5. 对于文学作品相关的问题，可以适当提供背景分析和解读""",
}
