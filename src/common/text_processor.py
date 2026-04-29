"""
文本处理模块

统一提供：
1. 文本清洗（换行符、空格、特殊字符、繁简转换）
2. 中文分词（jieba + 停用词过滤）
3. 文本分块（段落级，支持overlap）
4. 句子分割（中文句号/问号/感叹号分割）
"""
import jieba
import re
from typing import List
from config import RETRIEVAL_CONFIG

try:
    from opencc import OpenCC
    _T2S_CONVERTER = OpenCC('t2s')
except ImportError:
    _T2S_CONVERTER = None


class TextProcessor:
    
    def __init__(self):
        self.stop_words = {
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这', '那', '他', '她', '它', '们', '这个', '那个', '什么', '怎么',
            '可以', '就是', '这样', '然后', '还是', '但是', '因为', '所以', '如果', '虽然',
            '之', '乎', '者', '矣', '焉', '哉', '兮', '尔', '耳', '夫', '盖',
            '且', '则', '故', '乃', '遂', '以', '于', '为', '与', '及', '其', '或',
            '而', '将', '从', '至', '由', '被', '把', '比', '对', '向', '给', '让',
        }
    
    def clean_text(self, text: str, convert_t2s: bool = False) -> str:
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\r', '\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r' +\n', '\n', text)
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'\ufffd', '', text)
        
        if convert_t2s and _T2S_CONVERTER:
            text = _T2S_CONVERTER.convert(text)
        
        return text.strip()
    
    def tokenize(self, text: str, allow_single: bool = False) -> List[str]:
        text = self.clean_text(text, convert_t2s=True)
        tokens = jieba.lcut(text)
        if allow_single:
            return [t for t in tokens if t not in self.stop_words and t.strip()]
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]
    
    def split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[。！？；\n])', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 2]
    
    def chunk_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
        chunk_size = chunk_size or RETRIEVAL_CONFIG["chunk_size"]
        chunk_overlap = chunk_overlap if chunk_overlap is not None else RETRIEVAL_CONFIG.get("chunk_overlap", 50)
        
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            if len(current_chunk) + len(para) <= chunk_size:
                current_chunk += para + "\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                    overlap_text = current_chunk[-chunk_overlap:]
                    current_chunk = overlap_text + para + "\n"
                else:
                    current_chunk = para + "\n"
                
                if len(current_chunk) > chunk_size * 2:
                    sub_chunks = self.split_long_text(current_chunk, chunk_size, chunk_overlap)
                    chunks.extend(sub_chunks[:-1])
                    current_chunk = sub_chunks[-1] if sub_chunks else ""
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return [c for c in chunks if c]
    
    def split_long_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            if end < len(text):
                for sep in ['。', '！', '？', '\n', '；', '，', ' ']:
                    boundary = chunk.rfind(sep)
                    if boundary > chunk_size * 0.5:
                        chunk = text[start:start + boundary + 1]
                        end = start + boundary + 1
                        break
            
            if chunk.strip():
                chunks.append(chunk.strip())
            start = end - chunk_overlap if end < len(text) else end
        
        return chunks
