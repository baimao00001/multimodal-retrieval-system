"""
小说索引构建模块

功能：
1. 基于预处理数据构建章节级索引
2. 构建BM25索引（关键词检索）
3. 构建语义索引（向量检索）
4. 支持段落级精确定位
"""
import json
import logging
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class IndexChunk:
    chunk_id: int
    novel_title: str
    chapter_id: int
    chapter_title: str
    paragraph_id: int
    content: str
    char_count: int


class NovelIndexer:
    
    def __init__(self, processed_dir: str, index_dir: str, chunk_size: int = 500, chunk_overlap: int = 50):
        self.processed_dir = Path(processed_dir)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.chunks: List[IndexChunk] = []
        self.corpus: List[str] = []
        self.metadata: List[Dict] = []
        
        self.bm25_retriever = None
        self.semantic_retriever = None
    
    def load_processed_novels(self) -> List[Dict]:
        novels = []
        for f in sorted(self.processed_dir.glob("*_预处理.json")):
            try:
                with open(f, 'r', encoding='utf-8') as file:
                    novels.append(json.load(file))
            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"读取预处理文件失败 {f.name}: {e}")
        return novels
    
    def split_paragraphs(self, text: str) -> List[str]:
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        return paragraphs
    
    def build_chunks(self, novels: List[Dict]) -> List[IndexChunk]:
        chunks = []
        chunk_id = 0
        
        for novel in novels:
            title = novel["title"]
            logger.info(f"构建索引: {title}")
            
            for chapter in novel["chapters"]:
                ch_id = chapter["chapter_id"]
                ch_title = chapter["title"]
                content = chapter["content"]
                
                paragraphs = self.split_paragraphs(content)
                
                current_chunk = ""
                start_para_id = 0
                para_counter = 0
                
                for para in paragraphs:
                    if len(current_chunk) + len(para) <= self.chunk_size:
                        current_chunk += para + "\n"
                        para_counter += 1
                    else:
                        if current_chunk:
                            chunks.append(IndexChunk(
                                chunk_id=chunk_id,
                                novel_title=title,
                                chapter_id=ch_id,
                                chapter_title=ch_title,
                                paragraph_id=start_para_id,
                                content=current_chunk.strip(),
                                char_count=len(current_chunk.strip())
                            ))
                            chunk_id += 1
                        
                        start_para_id = start_para_id + para_counter
                        para_counter = 1
                        
                        if self.chunk_overlap > 0 and len(current_chunk) > self.chunk_overlap:
                            overlap = current_chunk[-self.chunk_overlap:]
                            current_chunk = overlap + para + "\n"
                        else:
                            current_chunk = para + "\n"
                        
                        if len(current_chunk) > self.chunk_size * 2:
                            from src.common.text_processor import TextProcessor
                            if not hasattr(self, '_text_processor'):
                                self._text_processor = TextProcessor()
                            sub_chunks = self._text_processor.split_long_text(current_chunk, self.chunk_size, self.chunk_overlap)
                            for sub in sub_chunks[:-1]:
                                chunks.append(IndexChunk(
                                    chunk_id=chunk_id,
                                    novel_title=title,
                                    chapter_id=ch_id,
                                    chapter_title=ch_title,
                                    paragraph_id=start_para_id,
                                    content=sub.strip(),
                                    char_count=len(sub.strip())
                                ))
                                chunk_id += 1
                            current_chunk = sub_chunks[-1] if sub_chunks else ""
                
                if current_chunk:
                    chunks.append(IndexChunk(
                        chunk_id=chunk_id,
                        novel_title=title,
                        chapter_id=ch_id,
                        chapter_title=ch_title,
                        paragraph_id=start_para_id,
                        content=current_chunk.strip(),
                        char_count=len(current_chunk.strip())
                    ))
                    chunk_id += 1
        
        return chunks
    
    def build_bm25_index(self):
        from src.common.bm25_retriever import BM25Retriever
        
        self.bm25_retriever = BM25Retriever()
        self.bm25_retriever.build_index(self.corpus, self.metadata)
        
        logger.info(f"BM25索引构建完成: {len(self.corpus)} 个文档片段")
    
    def build_semantic_index(self, secret_id: str = None, secret_key: str = None):
        from src.common.semantic_retriever import SemanticRetriever
        
        self.semantic_retriever = SemanticRetriever(secret_id=secret_id, secret_key=secret_key)
        
        if self.semantic_retriever.api_available:
            self.semantic_retriever.build_index(self.corpus, self.metadata)
            logger.info("语义索引构建完成")
        else:
            logger.warning("语义检索API不可用，跳过语义索引构建")
            self.semantic_retriever = None
    
    def build_all_indexes(self, secret_id: str = None, secret_key: str = None):
        novels = self.load_processed_novels()
        logger.info(f"加载 {len(novels)} 本预处理小说")
        
        self.chunks = self.build_chunks(novels)
        self.corpus = [ch.content for ch in self.chunks]
        self.metadata = [
            {
                "source": ch.novel_title,
                "chapter_id": ch.chapter_id,
                "chapter_title": ch.chapter_title,
                "paragraph_id": ch.paragraph_id,
                "chunk_id": ch.chunk_id,
                "char_count": ch.char_count,
            }
            for ch in self.chunks
        ]
        
        logger.info(f"共 {len(self.chunks)} 个索引片段")
        
        self.build_bm25_index()
        self.build_semantic_index(secret_id, secret_key)
        
        self.save_indexes()
        
        return {
            "total_chunks": len(self.chunks),
            "total_novels": len(novels),
            "bm25_built": self.bm25_retriever is not None,
            "semantic_built": self.semantic_retriever is not None,
        }
    
    def save_indexes(self):
        bm25_path = self.index_dir / "novel_bm25_index.pkl"
        semantic_path = self.index_dir / "novel_semantic_index.pkl"
        
        if self.bm25_retriever:
            self.bm25_retriever.save_index(str(bm25_path))
        
        if self.semantic_retriever:
            self.semantic_retriever.save_index(str(semantic_path))
        
        chunks_path = self.index_dir / "novel_chunks.json"
        chunks_data = [
            {
                "chunk_id": ch.chunk_id,
                "novel_title": ch.novel_title,
                "chapter_id": ch.chapter_id,
                "chapter_title": ch.chapter_title,
                "paragraph_id": ch.paragraph_id,
                "content": ch.content,
                "char_count": ch.char_count,
            }
            for ch in self.chunks
        ]
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"索引已保存至: {self.index_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    from config import PROCESSED_NOVELS_DIR, INDEX_DIR
    
    indexer = NovelIndexer(PROCESSED_NOVELS_DIR, INDEX_DIR)
    result = indexer.build_all_indexes()
    
    print(f"\n索引构建完成: {result}")
