"""
BM25关键词检索模块
"""
import pickle
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from rank_bm25 import BM25Okapi
from config import BM25_CONFIG, INDEX_DIR, RETRIEVAL_CONFIG
from src.common.text_processor import TextProcessor

logger = logging.getLogger(__name__)


class BM25Retriever:
    
    def __init__(self):
        self.text_processor = TextProcessor()
        self.bm25: Optional[BM25Okapi] = None
        self.corpus: List[str] = []
        self.tokenized_corpus: List[List[str]] = []
        self.doc_metadata: List[Dict] = []
    
    def build_index(self, documents: List[str], metadata: Optional[List[Dict]] = None):
        self.corpus = documents
        self.doc_metadata = metadata or [{} for _ in documents]
        
        logger.info(f"正在构建BM25索引，文档数量: {len(documents)}")
        self.tokenized_corpus = [self.text_processor.tokenize(doc) for doc in documents]
        
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=BM25_CONFIG["k1"],
            b=BM25_CONFIG["b"]
        )
        logger.info("BM25索引构建完成")
    
    def search(self, query: str, top_k: int = None) -> List[Tuple[int, float, str, Dict]]:
        if self.bm25 is None:
            raise ValueError("索引未构建")
        
        top_k = top_k or RETRIEVAL_CONFIG["default_top_k"]
        tokenized_query = self.text_processor.tokenize(query)
        
        if not tokenized_query:
            tokenized_query = self.text_processor.tokenize(query, allow_single=True)
        
        if not tokenized_query:
            return []
        
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((
                    int(idx),
                    float(scores[idx]),
                    self.corpus[idx],
                    self.doc_metadata[idx]
                ))
        
        return results
    
    def save_index(self, path: str = None):
        path = path or str(Path(INDEX_DIR) / "bm25_index.pkl")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "corpus": self.corpus,
            "tokenized_corpus": self.tokenized_corpus,
            "doc_metadata": self.doc_metadata
        }
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"BM25索引已保存至: {path}")
    
    def load_index(self, path: str = None):
        path = path or str(Path(INDEX_DIR) / "bm25_index.pkl")
        
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            
            self.corpus = data["corpus"]
            self.tokenized_corpus = data["tokenized_corpus"]
            self.doc_metadata = data["doc_metadata"]
            
            self.bm25 = BM25Okapi(
                self.tokenized_corpus,
                k1=BM25_CONFIG["k1"],
                b=BM25_CONFIG["b"]
            )
            
            logger.info(f"BM25索引已加载，文档数量: {len(self.corpus)}")
        except Exception as e:
            raise ValueError(f"BM25索引加载失败 ({path}): {e}")
    
    def get_document(self, doc_id: int) -> Tuple[str, Dict]:
        if doc_id < 0 or doc_id >= len(self.corpus):
            raise IndexError(f"doc_id {doc_id} 超出范围 (0-{len(self.corpus)-1})")
        return self.corpus[doc_id], self.doc_metadata[doc_id]
    
    def get_corpus_size(self) -> int:
        return len(self.corpus)
