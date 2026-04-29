"""
小说信息检索模块

功能：
1. 关键词检索（精确匹配+模糊匹配/BM25）
2. 关键句查找（句子级语义相似度匹配）
3. 精确定位到段落及章节，返回上下文信息
4. 多关键词组合检索（AND/OR逻辑）
5. 性能要求：单本小说检索响应时间不超过3秒
"""
import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    chunk_id: int
    novel_title: str
    chapter_id: int
    chapter_title: str
    paragraph_id: int
    content: str
    score: float
    score_details: Dict
    context_before: str = ""
    context_after: str = ""


class NovelRetriever:
    
    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.chunks: List[Dict] = []
        self.bm25_retriever = None
        self.semantic_retriever = None
        self.hybrid_retriever = None
        self._chunk_index: Dict[int, int] = {}
        
        self._load_chunks()
    
    def _load_chunks(self):
        chunks_path = self.index_dir / "novel_chunks.json"
        if chunks_path.exists():
            try:
                with open(chunks_path, 'r', encoding='utf-8') as f:
                    self.chunks = json.load(f)
                self._chunk_index = {chunk["chunk_id"]: i for i, chunk in enumerate(self.chunks)}
                logger.info(f"加载 {len(self.chunks)} 个索引片段")
            except (json.JSONDecodeError, KeyError) as e:
                logger.error(f"索引片段文件损坏: {e}")
                self.chunks = []
                self._chunk_index = {}
    
    def load_indexes(self):
        from src.common.bm25_retriever import BM25Retriever
        from src.common.semantic_retriever import SemanticRetriever
        from src.common.hybrid_retriever import HybridRetriever
        
        bm25_path = self.index_dir / "novel_bm25_index.pkl"
        semantic_path = self.index_dir / "novel_semantic_index.pkl"
        
        if bm25_path.exists():
            self.bm25_retriever = BM25Retriever()
            self.bm25_retriever.load_index(str(bm25_path))
        
        if semantic_path.exists():
            self.semantic_retriever = SemanticRetriever()
            try:
                self.semantic_retriever.load_index(str(semantic_path))
            except Exception as e:
                logger.warning(f"语义索引加载失败: {e}")
                self.semantic_retriever = None
        
        if self.bm25_retriever or self.semantic_retriever:
            self.hybrid_retriever = HybridRetriever(
                bm25_retriever=self.bm25_retriever,
                semantic_retriever=self.semantic_retriever
            )
        
        logger.info("索引加载完成")
    
    def _get_context(self, chunk_id: int, context_chars: int = 200) -> Tuple[str, str]:
        before = ""
        after = ""
        
        target_idx = self._chunk_index.get(chunk_id)
        if target_idx is None:
            return before, after
        
        target_chunk = self.chunks[target_idx]
        target_novel = target_chunk["novel_title"]
        target_chapter = target_chunk["chapter_id"]
        
        for i in range(target_idx - 1, -1, -1):
            c = self.chunks[i]
            if c["novel_title"] == target_novel and c["chapter_id"] == target_chapter:
                content = c["content"]
                before = content[-context_chars:] if len(content) > context_chars else content
                break
        
        for i in range(target_idx + 1, len(self.chunks)):
            c = self.chunks[i]
            if c["novel_title"] == target_novel and c["chapter_id"] == target_chapter:
                content = c["content"]
                after = content[:context_chars] if len(content) > context_chars else content
                break
        
        return before, after
    
    def search(self, query: str, mode: str = "hybrid", top_k: int = 5,
               novel_filter: str = None, context_chars: int = 200) -> List[SearchResult]:
        start_time = time.time()
        
        if not query or not query.strip():
            logger.warning("查询内容为空")
            return []
        
        if mode == "exact":
            return self.search_exact(query, top_k=top_k, novel_filter=novel_filter,
                                     context_chars=context_chars)
        
        if mode == "sentence":
            return self.search_sentence(query, top_k=top_k, novel_filter=novel_filter)
        
        if not self.hybrid_retriever:
            if self.bm25_retriever:
                raw_results = self.bm25_retriever.search(query, top_k=top_k * 3)
                raw_results = [(r[0], r[1], r[2], r[3], {"bm25_score": r[1]}) for r in raw_results]
            else:
                logger.error("无可用的检索器")
                return []
        else:
            raw_results = self.hybrid_retriever.search(query=query, mode=mode, top_k=top_k * 3)
        
        results = []
        for doc_id, score, text, meta, score_details in raw_results:
            if novel_filter and meta.get("source") != novel_filter:
                continue
            
            before, after = self._get_context(meta.get("chunk_id", doc_id), context_chars)
            
            results.append(SearchResult(
                chunk_id=meta.get("chunk_id", doc_id),
                novel_title=meta.get("source", "未知"),
                chapter_id=meta.get("chapter_id", 0),
                chapter_title=meta.get("chapter_title", ""),
                paragraph_id=meta.get("paragraph_id", 0),
                content=text,
                score=score,
                score_details=score_details,
                context_before=before,
                context_after=after,
            ))
            
            if len(results) >= top_k:
                break
        
        elapsed = time.time() - start_time
        logger.info(f"检索完成: {len(results)} 个结果, 耗时 {elapsed:.3f}s")
        
        return results
    
    def search_exact(self, keyword: str, top_k: int = 10, novel_filter: str = None,
                     context_chars: int = 200) -> List[SearchResult]:
        start_time = time.time()
        
        if not keyword or not keyword.strip():
            return []
        
        results = []
        for chunk in self.chunks:
            if novel_filter and chunk.get("novel_title") != novel_filter:
                continue
            
            content = chunk.get("content", "")
            count = content.count(keyword)
            if count == 0:
                continue
            
            score = count / max(len(content), 1) * 1000
            
            chunk_id = chunk.get("chunk_id", 0)
            before, after = self._get_context(chunk_id, context_chars)
            
            results.append(SearchResult(
                chunk_id=chunk_id,
                novel_title=chunk.get("novel_title", "未知"),
                chapter_id=chunk.get("chapter_id", 0),
                chapter_title=chunk.get("chapter_title", ""),
                paragraph_id=chunk.get("paragraph_id", 0),
                content=content,
                score=score,
                score_details={"exact_match": True, "match_count": count, "keyword": keyword},
                context_before=before,
                context_after=after,
            ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        results = results[:top_k]
        
        elapsed = time.time() - start_time
        logger.info(f"精确匹配完成: {len(results)} 个结果, 耗时 {elapsed:.3f}s")
        
        return results
    
    def search_keywords(self, keywords: List[str], mode: str = "hybrid", top_k: int = 5,
                        logic: str = "AND", novel_filter: str = None) -> List[SearchResult]:
        if not keywords:
            return []
        
        if logic == "AND":
            return self._search_keywords_and(keywords, mode=mode, top_k=top_k, novel_filter=novel_filter)
        elif logic == "OR":
            return self._search_keywords_or(keywords, mode=mode, top_k=top_k, novel_filter=novel_filter)
        else:
            combined_query = " ".join(keywords)
            return self.search(combined_query, mode=mode, top_k=top_k, novel_filter=novel_filter)
    
    def _search_keywords_and(self, keywords: List[str], mode: str = "hybrid",
                              top_k: int = 5, novel_filter: str = None) -> List[SearchResult]:
        all_results = {}
        
        for kw in keywords:
            results = self.search(kw, mode=mode, top_k=top_k * 5, novel_filter=novel_filter)
            for r in results:
                key = (r.novel_title, r.chapter_id, r.chunk_id)
                if key not in all_results:
                    all_results[key] = {"result": r, "matched_keywords": set(), "total_score": 0.0}
                all_results[key]["matched_keywords"].add(kw)
                all_results[key]["total_score"] += r.score
        
        and_results = []
        keyword_set = set(keywords)
        for key, data in all_results.items():
            if keyword_set.issubset(data["matched_keywords"]):
                r = data["result"]
                and_results.append(SearchResult(
                    chunk_id=r.chunk_id,
                    novel_title=r.novel_title,
                    chapter_id=r.chapter_id,
                    chapter_title=r.chapter_title,
                    paragraph_id=r.paragraph_id,
                    content=r.content,
                    score=data["total_score"],
                    score_details={"logic": "AND", "matched_keywords": list(data["matched_keywords"]),
                                   "bm25_score": r.score_details.get("bm25_score", 0)},
                    context_before=r.context_before,
                    context_after=r.context_after,
                ))
        
        and_results.sort(key=lambda x: x.score, reverse=True)
        return and_results[:top_k]
    
    def _search_keywords_or(self, keywords: List[str], mode: str = "hybrid",
                             top_k: int = 5, novel_filter: str = None) -> List[SearchResult]:
        all_results = {}
        
        for kw in keywords:
            results = self.search(kw, mode=mode, top_k=top_k * 3, novel_filter=novel_filter)
            for r in results:
                key = (r.novel_title, r.chapter_id, r.chunk_id)
                if key not in all_results:
                    all_results[key] = {"result": r, "matched_keywords": set(), "total_score": 0.0}
                all_results[key]["matched_keywords"].add(kw)
                all_results[key]["total_score"] += r.score
        
        or_results = []
        for key, data in all_results.items():
            r = data["result"]
            or_results.append(SearchResult(
                chunk_id=r.chunk_id,
                novel_title=r.novel_title,
                chapter_id=r.chapter_id,
                chapter_title=r.chapter_title,
                paragraph_id=r.paragraph_id,
                content=r.content,
                score=data["total_score"],
                score_details={"logic": "OR", "matched_keywords": list(data["matched_keywords"]),
                               "bm25_score": r.score_details.get("bm25_score", 0)},
                context_before=r.context_before,
                context_after=r.context_after,
            ))
        
        or_results.sort(key=lambda x: x.score, reverse=True)
        return or_results[:top_k]
    
    def search_in_novel(self, query: str, novel_title: str, mode: str = "hybrid",
                        top_k: int = 5) -> List[SearchResult]:
        return self.search(query, mode=mode, top_k=top_k, novel_filter=novel_title)
    
    def search_sentence(self, sentence: str, top_k: int = 5, novel_filter: str = None) -> List[SearchResult]:
        from src.common.text_processor import TextProcessor
        
        tp = TextProcessor()
        
        chunk_results = self.search(sentence, mode="semantic" if self.semantic_retriever and self.semantic_retriever.is_available() else "bm25",
                                    top_k=top_k * 3, novel_filter=novel_filter)
        
        sentence_results = []
        for r in chunk_results:
            sentences = tp.split_sentences(r.content)
            
            best_sentence = None
            best_overlap = 0
            
            query_chars = set(sentence)
            for s in sentences:
                s_chars = set(s)
                overlap = len(query_chars & s_chars) / max(len(query_chars | s_chars), 1)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sentence = s
            
            if best_sentence and best_overlap > 0.1:
                sentence_results.append(SearchResult(
                    chunk_id=r.chunk_id,
                    novel_title=r.novel_title,
                    chapter_id=r.chapter_id,
                    chapter_title=r.chapter_title,
                    paragraph_id=r.paragraph_id,
                    content=best_sentence,
                    score=r.score * best_overlap,
                    score_details={"sentence_match": True, "similarity": round(best_overlap, 3),
                                   "chunk_score": r.score, "bm25_score": r.score_details.get("bm25_score", 0)},
                    context_before=r.content[:200],
                    context_after="",
                ))
        
        sentence_results.sort(key=lambda x: x.score, reverse=True)
        return sentence_results[:top_k]
    
    def get_novel_chapters(self, novel_title: str) -> List[Dict]:
        chapters = {}
        for chunk in self.chunks:
            if chunk["novel_title"] == novel_title:
                ch_id = chunk["chapter_id"]
                if ch_id not in chapters:
                    chapters[ch_id] = {
                        "chapter_id": ch_id,
                        "chapter_title": chunk["chapter_title"],
                        "chunk_count": 0,
                        "total_chars": 0,
                    }
                chapters[ch_id]["chunk_count"] += 1
                chapters[ch_id]["total_chars"] += chunk["char_count"]
        
        return sorted(chapters.values(), key=lambda x: x["chapter_id"])
    
    def get_statistics(self) -> Dict:
        novels = set()
        total_chars = 0
        for chunk in self.chunks:
            novels.add(chunk["novel_title"])
            total_chars += chunk["char_count"]
        
        return {
            "total_chunks": len(self.chunks),
            "total_novels": len(novels),
            "total_chars": total_chars,
            "novels": list(novels),
            "bm25_available": self.bm25_retriever is not None,
            "semantic_available": self.semantic_retriever is not None and self.semantic_retriever.is_available(),
        }
