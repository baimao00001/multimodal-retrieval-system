"""
混合检索模块 - 结合BM25和语义检索

支持降级：当语义检索不可用时自动降级为纯BM25检索
"""
import logging
from typing import List, Dict, Tuple, Optional
from config import RETRIEVAL_CONFIG
from src.common.bm25_retriever import BM25Retriever
from src.common.semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    
    def __init__(
        self,
        bm25_retriever: Optional[BM25Retriever] = None,
        semantic_retriever: Optional[SemanticRetriever] = None,
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6
    ):
        self.bm25_retriever = bm25_retriever
        self.semantic_retriever = semantic_retriever
        total = bm25_weight + semantic_weight
        if total > 0:
            self.bm25_weight = bm25_weight / total
            self.semantic_weight = semantic_weight / total
        else:
            self.bm25_weight = 0.4
            self.semantic_weight = 0.6
        self._semantic_available = semantic_retriever is not None and semantic_retriever.is_available()
    
    def set_retrievers(self, bm25: BM25Retriever, semantic: SemanticRetriever):
        self.bm25_retriever = bm25
        self.semantic_retriever = semantic
        self._semantic_available = semantic.is_available()
        if not self._semantic_available:
            logger.warning("语义检索不可用，混合检索将降级为纯BM25检索")
    
    def _normalize_scores(self, results: List[Tuple]) -> Dict[int, float]:
        if not results:
            return {}
        
        scores = [r[1] for r in results]
        max_score = max(scores)
        if max_score <= 0:
            max_score = 1
        min_score = min(scores)
        if max_score == min_score:
            return {r[0]: 1.0 for r in results}
        score_range = max_score - min_score
        
        return {r[0]: (r[1] - min_score) / score_range for r in results}
    
    def _search_bm25(self, query: str, top_k: int) -> List[Tuple]:
        if not self.bm25_retriever:
            return []
        try:
            return self.bm25_retriever.search(query, top_k=top_k)
        except Exception as e:
            logger.error(f"BM25检索失败: {e}")
            return []
    
    def _search_semantic(self, query: str, top_k: int) -> List[Tuple]:
        if not self.semantic_retriever:
            return []
        if not self._semantic_available and not self.semantic_retriever.is_available():
            return []
        try:
            return self.semantic_retriever.search(query, top_k=top_k)
        except Exception as e:
            logger.warning(f"语义检索不可用，降级为BM25: {e}")
            self._semantic_available = False
            return []
    
    def search(
        self,
        query: str,
        top_k: int = None,
        mode: str = "hybrid"
    ) -> List[Tuple[int, float, str, Dict, Dict]]:
        top_k = top_k or RETRIEVAL_CONFIG["default_top_k"]
        
        if mode == "bm25":
            results = self._search_bm25(query, top_k)
            return [(r[0], r[1], r[2], r[3], {"bm25_score": r[1]}) for r in results]
        
        elif mode == "semantic":
            results = self._search_semantic(query, top_k)
            if not results:
                logger.info("语义检索无结果，降级为BM25检索")
                results = self._search_bm25(query, top_k)
                return [(r[0], r[1], r[2], r[3], {"bm25_score": r[1], "fallback": True}) for r in results]
            return [(r[0], r[1], r[2], r[3], {"semantic_score": r[1]}) for r in results]
        
        elif mode == "hybrid":
            if not self.bm25_retriever and not self.semantic_retriever:
                return []
            
            if not self.bm25_retriever:
                logger.info("BM25不可用，混合检索降级为纯语义检索")
                results = self._search_semantic(query, top_k)
                return [(r[0], r[1], r[2], r[3], {"semantic_score": r[1], "fallback": True}) for r in results]
            
            if not self._semantic_available:
                logger.info("语义检索不可用，混合检索降级为纯BM25检索")
                results = self._search_bm25(query, top_k)
                return [(r[0], r[1], r[2], r[3], {"bm25_score": r[1], "fallback": True}) for r in results]
            
            bm25_results = self._search_bm25(query, top_k * 2)
            semantic_results = self._search_semantic(query, top_k * 2)
            
            if not semantic_results:
                logger.info("语义检索不可用，混合检索降级为纯BM25")
                results = bm25_results[:top_k]
                return [(r[0], r[1], r[2], r[3], {"bm25_score": r[1], "fallback": True}) for r in results]
            
            bm25_scores = self._normalize_scores(bm25_results)
            semantic_scores = self._normalize_scores(semantic_results)
            
            all_doc_ids = set(bm25_scores.keys()) | set(semantic_scores.keys())
            
            combined_scores = {}
            for doc_id in all_doc_ids:
                bm25_score = bm25_scores.get(doc_id, 0)
                semantic_score = semantic_scores.get(doc_id, 0)
                combined_scores[doc_id] = (
                    self.bm25_weight * bm25_score + 
                    self.semantic_weight * semantic_score
                )
            
            sorted_docs = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            
            results = []
            for doc_id, combined_score in sorted_docs:
                try:
                    doc_text, doc_meta = self.bm25_retriever.get_document(doc_id)
                except (IndexError, AttributeError):
                    if self.semantic_retriever:
                        try:
                            doc_text, doc_meta = self.semantic_retriever.get_document(doc_id)
                        except (IndexError, AttributeError):
                            continue
                    else:
                        continue
                score_details = {
                    "combined_score": combined_score,
                    "bm25_score": bm25_scores.get(doc_id, 0),
                    "semantic_score": semantic_scores.get(doc_id, 0)
                }
                results.append((doc_id, combined_score, doc_text, doc_meta, score_details))
            
            return results
        
        return []
    
    def set_weights(self, bm25_weight: float, semantic_weight: float):
        total = bm25_weight + semantic_weight
        if total <= 0:
            self.bm25_weight = 0.4
            self.semantic_weight = 0.6
        else:
            self.bm25_weight = bm25_weight / total
            self.semantic_weight = semantic_weight / total
    
    def is_semantic_available(self) -> bool:
        return self._semantic_available and self.semantic_retriever is not None and self.semantic_retriever.is_available()
