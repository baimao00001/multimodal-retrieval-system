"""
教材信息检索模块

功能：
1. 关键词检索（精确匹配+模糊匹配/BM25）
2. 按学科/年级/出版社筛选
3. 精确定位到具体教材及片段，返回上下文信息
4. 多关键词组合检索（AND/OR逻辑）
5. 性能要求：检索响应时间不超过3秒
"""
import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TextbookSearchResult:
    chunk_id: int
    filename: str
    subject: str
    grade: str
    publisher: str
    page_range: str
    content: str
    score: float
    score_details: Dict
    context_before: str = ""
    context_after: str = ""
    image_paths: List[str] = field(default_factory=list)
    chunk_type: str = "text"
    source_page: int = 0


class TextbookRetriever:

    def __init__(self, index_dir: str):
        self.index_dir = Path(index_dir)
        self.chunks: List[Dict] = []
        self.bm25_retriever = None
        self.semantic_retriever = None
        self.hybrid_retriever = None
        self._chunk_index: Dict[int, int] = {}

        self._load_chunks()

    def _load_chunks(self):
        chunks_path = self.index_dir / "textbook_chunks.json"
        if chunks_path.exists():
            try:
                with open(chunks_path, 'r', encoding='utf-8') as f:
                    self.chunks = json.load(f)
                self._chunk_index = {chunk["chunk_id"]: i for i, chunk in enumerate(self.chunks)}
                logger.info(f"加载 {len(self.chunks)} 个教材索引片段")
            except (json.JSONDecodeError, KeyError) as e:
                logger.error(f"教材索引片段文件损坏: {e}")
                self.chunks = []
                self._chunk_index = {}

    def load_indexes(self):
        from src.common.bm25_retriever import BM25Retriever
        from src.common.semantic_retriever import SemanticRetriever
        from src.common.hybrid_retriever import HybridRetriever

        bm25_path = self.index_dir / "textbook_bm25_index.pkl"
        semantic_path = self.index_dir / "textbook_semantic_index.pkl"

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

        logger.info("教材索引加载完成")

    def _get_context(self, chunk_id: int, context_chars: int = 200) -> Tuple[str, str]:
        before = ""
        after = ""

        target_idx = self._chunk_index.get(chunk_id)
        if target_idx is None:
            return before, after

        target_chunk = self.chunks[target_idx]
        target_filename = target_chunk["filename"]

        for i in range(target_idx - 1, -1, -1):
            c = self.chunks[i]
            if c["filename"] == target_filename:
                content = c["content"]
                before = content[-context_chars:] if len(content) > context_chars else content
                break

        for i in range(target_idx + 1, len(self.chunks)):
            c = self.chunks[i]
            if c["filename"] == target_filename:
                content = c["content"]
                after = content[:context_chars] if len(content) > context_chars else content
                break

        return before, after

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5,
               subject_filter: str = None, grade_filter: str = None,
               publisher_filter: str = None, context_chars: int = 200) -> List[TextbookSearchResult]:
        start_time = time.time()

        if not query or not query.strip():
            logger.warning("查询内容为空")
            return []

        if mode == "exact":
            return self.search_exact(query, top_k=top_k, subject_filter=subject_filter,
                                     grade_filter=grade_filter, publisher_filter=publisher_filter,
                                     context_chars=context_chars)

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
            if subject_filter and meta.get("subject") != subject_filter:
                continue
            if grade_filter and meta.get("grade") != grade_filter:
                continue
            if publisher_filter and publisher_filter not in meta.get("publisher", ""):
                continue

            before, after = self._get_context(meta.get("chunk_id", doc_id), context_chars)

            results.append(TextbookSearchResult(
                chunk_id=meta.get("chunk_id", doc_id),
                filename=meta.get("source", "未知"),
                subject=meta.get("subject", ""),
                grade=meta.get("grade", ""),
                publisher=meta.get("publisher", ""),
                page_range=meta.get("page_range", ""),
                content=text,
                score=score,
                score_details=score_details,
                context_before=before,
                context_after=after,
                image_paths=meta.get("image_paths", []),
                chunk_type=meta.get("chunk_type", "text"),
                source_page=meta.get("source_page", 0),
            ))

            if len(results) >= top_k:
                break

        elapsed = time.time() - start_time
        logger.info(f"教材检索完成: {len(results)} 个结果, 耗时 {elapsed:.3f}s")

        return results

    def search_exact(self, keyword: str, top_k: int = 10, subject_filter: str = None,
                     grade_filter: str = None, publisher_filter: str = None,
                     context_chars: int = 200) -> List[TextbookSearchResult]:
        start_time = time.time()

        if not keyword or not keyword.strip():
            return []

        results = []
        for chunk in self.chunks:
            if subject_filter and chunk.get("subject") != subject_filter:
                continue
            if grade_filter and chunk.get("grade") != grade_filter:
                continue
            if publisher_filter and publisher_filter not in chunk.get("publisher", ""):
                continue

            content = chunk.get("content", "")
            count = content.count(keyword)
            if count == 0:
                continue

            score = count / max(len(content), 1) * 1000

            chunk_id = chunk.get("chunk_id", 0)
            before, after = self._get_context(chunk_id, context_chars)

            results.append(TextbookSearchResult(
                chunk_id=chunk_id,
                filename=chunk.get("filename", "未知"),
                subject=chunk.get("subject", ""),
                grade=chunk.get("grade", ""),
                publisher=chunk.get("publisher", ""),
                page_range=chunk.get("page_range", ""),
                content=content,
                score=score,
                score_details={"exact_match": True, "match_count": count, "keyword": keyword},
                context_before=before,
                context_after=after,
                image_paths=chunk.get("image_paths", []),
                chunk_type=chunk.get("chunk_type", "text"),
                source_page=chunk.get("source_page", 0),
            ))

        results.sort(key=lambda x: x.score, reverse=True)
        results = results[:top_k]

        elapsed = time.time() - start_time
        logger.info(f"教材精确匹配完成: {len(results)} 个结果, 耗时 {elapsed:.3f}s")

        return results

    def search_keywords(self, keywords: List[str], mode: str = "hybrid", top_k: int = 5,
                        logic: str = "AND", subject_filter: str = None,
                        grade_filter: str = None, publisher_filter: str = None) -> List[TextbookSearchResult]:
        if not keywords:
            return []

        if logic == "AND":
            return self._search_keywords_and(keywords, mode=mode, top_k=top_k,
                                              subject_filter=subject_filter,
                                              grade_filter=grade_filter,
                                              publisher_filter=publisher_filter)
        elif logic == "OR":
            return self._search_keywords_or(keywords, mode=mode, top_k=top_k,
                                             subject_filter=subject_filter,
                                             grade_filter=grade_filter,
                                             publisher_filter=publisher_filter)
        else:
            combined_query = " ".join(keywords)
            return self.search(combined_query, mode=mode, top_k=top_k,
                               subject_filter=subject_filter,
                               grade_filter=grade_filter,
                               publisher_filter=publisher_filter)

    def _search_keywords_and(self, keywords: List[str], mode: str = "hybrid",
                              top_k: int = 5, subject_filter: str = None,
                              grade_filter: str = None, publisher_filter: str = None) -> List[TextbookSearchResult]:
        all_results = {}

        for kw in keywords:
            results = self.search(kw, mode=mode, top_k=top_k * 5,
                                   subject_filter=subject_filter,
                                   grade_filter=grade_filter,
                                   publisher_filter=publisher_filter)
            for r in results:
                key = (r.filename, r.chunk_id)
                if key not in all_results:
                    all_results[key] = {"result": r, "matched_keywords": set(), "total_score": 0.0}
                all_results[key]["matched_keywords"].add(kw)
                all_results[key]["total_score"] += r.score

        and_results = []
        keyword_set = set(keywords)
        for key, data in all_results.items():
            if keyword_set.issubset(data["matched_keywords"]):
                r = data["result"]
                and_results.append(TextbookSearchResult(
                    chunk_id=r.chunk_id, filename=r.filename, subject=r.subject,
                    grade=r.grade, publisher=r.publisher, page_range=r.page_range,
                    content=r.content, score=data["total_score"],
                    score_details={"logic": "AND", "matched_keywords": list(data["matched_keywords"]),
                                   "bm25_score": r.score_details.get("bm25_score", 0)},
                    context_before=r.context_before, context_after=r.context_after,
                    image_paths=r.image_paths, chunk_type=r.chunk_type,
                    source_page=r.source_page,
                ))

        and_results.sort(key=lambda x: x.score, reverse=True)
        return and_results[:top_k]

    def _search_keywords_or(self, keywords: List[str], mode: str = "hybrid",
                             top_k: int = 5, subject_filter: str = None,
                             grade_filter: str = None, publisher_filter: str = None) -> List[TextbookSearchResult]:
        all_results = {}

        for kw in keywords:
            results = self.search(kw, mode=mode, top_k=top_k * 3,
                                   subject_filter=subject_filter,
                                   grade_filter=grade_filter,
                                   publisher_filter=publisher_filter)
            for r in results:
                key = (r.filename, r.chunk_id)
                if key not in all_results:
                    all_results[key] = {"result": r, "matched_keywords": set(), "total_score": 0.0}
                all_results[key]["matched_keywords"].add(kw)
                all_results[key]["total_score"] += r.score

        or_results = []
        for key, data in all_results.items():
            r = data["result"]
            or_results.append(TextbookSearchResult(
                chunk_id=r.chunk_id, filename=r.filename, subject=r.subject,
                grade=r.grade, publisher=r.publisher, page_range=r.page_range,
                content=r.content, score=data["total_score"],
                score_details={"logic": "OR", "matched_keywords": list(data["matched_keywords"]),
                               "bm25_score": r.score_details.get("bm25_score", 0)},
                context_before=r.context_before, context_after=r.context_after,
                image_paths=r.image_paths, chunk_type=r.chunk_type,
                source_page=r.source_page,
            ))

        or_results.sort(key=lambda x: x.score, reverse=True)
        return or_results[:top_k]

    def search_by_subject(self, query: str, subject: str, mode: str = "hybrid",
                          top_k: int = 5) -> List[TextbookSearchResult]:
        return self.search(query, mode=mode, top_k=top_k, subject_filter=subject)

    def search_by_grade(self, query: str, grade: str, mode: str = "hybrid",
                        top_k: int = 5) -> List[TextbookSearchResult]:
        return self.search(query, mode=mode, top_k=top_k, grade_filter=grade)

    def search_by_publisher(self, query: str, publisher: str, mode: str = "hybrid",
                            top_k: int = 5) -> List[TextbookSearchResult]:
        return self.search(query, mode=mode, top_k=top_k, publisher_filter=publisher)

    def get_subjects(self) -> List[str]:
        subjects = set()
        for chunk in self.chunks:
            if chunk.get("subject") and chunk["subject"] != "未分类":
                subjects.add(chunk["subject"])
        return sorted(subjects)

    def get_grades(self) -> List[str]:
        grades = set()
        for chunk in self.chunks:
            if chunk.get("grade") and chunk["grade"] != "未分类":
                grades.add(chunk["grade"])
        return sorted(grades)

    def get_publishers(self) -> List[str]:
        publishers = set()
        for chunk in self.chunks:
            if chunk.get("publisher") and chunk["publisher"] != "未分类":
                publishers.add(chunk["publisher"])
        return sorted(publishers)

    def get_statistics(self) -> Dict:
        filenames = set()
        subjects = set()
        grades = set()
        publishers = set()
        total_chars = 0
        for chunk in self.chunks:
            filenames.add(chunk.get("filename", "未知"))
            if chunk.get("subject") and chunk["subject"] != "未分类":
                subjects.add(chunk["subject"])
            if chunk.get("grade") and chunk["grade"] != "未分类":
                grades.add(chunk["grade"])
            if chunk.get("publisher") and chunk["publisher"] != "未分类":
                publishers.add(chunk["publisher"])
            total_chars += chunk.get("char_count", 0)

        return {
            "total_chunks": len(self.chunks),
            "total_textbooks": len(filenames),
            "total_subjects": len(subjects),
            "total_grades": len(grades),
            "total_chars": total_chars,
            "subjects": sorted(subjects),
            "grades": sorted(grades),
            "publishers": sorted(publishers),
            "bm25_available": self.bm25_retriever is not None,
            "semantic_available": self.semantic_retriever is not None and self.semantic_retriever.is_available(),
        }

    def search_images(self, query: str, mode: str = "hybrid", top_k: int = 5,
                       subject_filter: str = None, grade_filter: str = None,
                       publisher_filter: str = None) -> List[TextbookSearchResult]:
        all_results = self.search(query, mode=mode, top_k=min(top_k * 5, 50),
                                   subject_filter=subject_filter,
                                   grade_filter=grade_filter,
                                   publisher_filter=publisher_filter)
        image_results = [r for r in all_results
                         if r.chunk_type in ("image_desc", "page_render")]
        if len(image_results) < top_k:
            text_results = [r for r in all_results if r.chunk_type == "text"]
            image_results.extend(text_results[:top_k - len(image_results)])
        return image_results[:top_k]

    def boost_image_chunks(self, results: List[TextbookSearchResult],
                            boost_factor: float = 1.2) -> List[TextbookSearchResult]:
        boosted = []
        for r in results:
            if r.chunk_type in ("image_desc", "page_render"):
                new_score = r.score * boost_factor
                boosted.append(TextbookSearchResult(
                    chunk_id=r.chunk_id,
                    filename=r.filename,
                    subject=r.subject,
                    grade=r.grade,
                    publisher=r.publisher,
                    page_range=r.page_range,
                    content=r.content,
                    score=new_score,
                    score_details={**r.score_details, "boosted": True,
                                   "boost_factor": boost_factor,
                                   "original_score": r.score},
                    context_before=r.context_before,
                    context_after=r.context_after,
                    image_paths=r.image_paths,
                    chunk_type=r.chunk_type,
                    source_page=r.source_page,
                ))
            else:
                boosted.append(r)

        boosted.sort(key=lambda x: x.score, reverse=True)
        return boosted

    def merge_same_page_results(self, results: List[TextbookSearchResult],
                                 top_k: int = 5) -> List[TextbookSearchResult]:
        page_groups: Dict[tuple, List[TextbookSearchResult]] = {}
        for r in results:
            if r.source_page == 0:
                key = (r.filename, r.chunk_id)
            else:
                key = (r.filename, r.source_page)
            if key not in page_groups:
                page_groups[key] = []
            page_groups[key].append(r)

        merged = []
        for key, group in page_groups.items():
            if len(group) == 1:
                merged.append(group[0])
            else:
                best = max(group, key=lambda x: x.score)
                all_image_paths = []
                image_descs = []
                for r in group:
                    all_image_paths.extend(r.image_paths)
                    if r.chunk_type in ("image_desc", "page_render"):
                        image_descs.append(r.content)

                content = best.content
                if image_descs and best.chunk_type == "text":
                    content = best.content + "\n[关联图片描述: " + "; ".join(image_descs) + "]"

                merged.append(TextbookSearchResult(
                    chunk_id=best.chunk_id,
                    filename=best.filename,
                    subject=best.subject,
                    grade=best.grade,
                    publisher=best.publisher,
                    page_range=best.page_range,
                    content=content,
                    score=best.score,
                    score_details=best.score_details,
                    context_before=best.context_before,
                    context_after=best.context_after,
                    image_paths=list(dict.fromkeys(all_image_paths)),
                    chunk_type=best.chunk_type,
                    source_page=best.source_page,
                ))

        merged.sort(key=lambda x: x.score, reverse=True)
        return merged[:top_k]

    def get_image_for_chunk(self, chunk_id: int) -> List[str]:
        idx = self._chunk_index.get(chunk_id)
        if idx is not None and idx < len(self.chunks):
            chunk = self.chunks[idx]
            return chunk.get("image_paths", [])
        return []

    def has_image_chunks(self) -> bool:
        return any(c.get("chunk_type") in ("image_desc", "page_render")
                   for c in self.chunks)
