"""
小说数据预处理模块

功能：
1. 文本清洗（去除Gutenberg头部/尾部、特殊字符、统一编码）
2. 章节自动划分与标记
3. 数据标准化（统一格式、命名规范）
4. 异常值处理与数据验证
"""
import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Chapter:
    chapter_id: int
    title: str
    content: str
    start_pos: int
    end_pos: int
    char_count: int


@dataclass
class ProcessedNovel:
    title: str
    author: str
    source_file: str
    total_chars: int
    total_chapters: int
    chapters: List[Chapter] = field(default_factory=list)
    encoding: str = "utf-8"
    quality_score: float = 0.0
    quality_passed: bool = False


class NovelPreprocessor:
    
    GUTENBERG_START = "*** START OF THE PROJECT GUTENBERG EBOOK"
    GUTENBERG_END = "*** END OF THE PROJECT GUTENBERG EBOOK"
    
    CHAPTER_PATTERNS = [
        re.compile(r'^第[一二三四五六七八九十百千万零〇\d]+[回章节卷部篇]', re.MULTILINE),
        re.compile(r'^Chapter\s+\d+', re.MULTILINE | re.IGNORECASE),
    ]
    
    QUALITY_STANDARDS = {
        "min_total_chars": 100000,
        "min_chapter_chars": 100,
        "max_encoding_issues_ratio": 0.001,
        "min_chinese_ratio": 0.3,
    }
    
    def __init__(self, novels_dir: str, output_dir: str):
        self.novels_dir = Path(novels_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.processed_novels: List[ProcessedNovel] = []
    
    def clean_gutenberg_headers(self, text: str) -> Tuple[str, bool]:
        start_idx = text.find(self.GUTENBERG_START)
        if start_idx != -1:
            after_start = text.find("\n", start_idx)
            if after_start != -1:
                text = text[after_start + 1:]
        
        end_idx = text.find(self.GUTENBERG_END)
        if end_idx != -1:
            text = text[:end_idx]
        
        return text.strip(), start_idx != -1
    
    def clean_text(self, text: str) -> str:
        from src.common.text_processor import TextProcessor
        tp = TextProcessor()
        return tp.clean_text(text, convert_t2s=True)
    
    def detect_chapters(self, text: str) -> List[Tuple[int, str]]:
        matches = []
        for pattern in self.CHAPTER_PATTERNS:
            for m in pattern.finditer(text):
                matches.append((m.start(), m.group().strip()))
        
        matches.sort(key=lambda x: x[0])
        
        seen = set()
        unique_matches = []
        for pos, title in matches:
            if pos not in seen:
                seen.add(pos)
                unique_matches.append((pos, title))
        
        return unique_matches
    
    def split_chapters(self, text: str) -> List[Chapter]:
        chapter_markers = self.detect_chapters(text)
        
        if not chapter_markers:
            return [Chapter(
                chapter_id=1,
                title="全文",
                content=text,
                start_pos=0,
                end_pos=len(text),
                char_count=len(text)
            )]
        
        chapters = []
        for i, (start_pos, title) in enumerate(chapter_markers):
            if i + 1 < len(chapter_markers):
                end_pos = chapter_markers[i + 1][0]
            else:
                end_pos = len(text)
            
            content = text[start_pos:end_pos].strip()
            
            chapters.append(Chapter(
                chapter_id=i + 1,
                title=title,
                content=content,
                start_pos=start_pos,
                end_pos=end_pos,
                char_count=len(content)
            ))
        
        return chapters
    
    def validate_quality(self, novel: ProcessedNovel, raw_encoding_issues: int = 0) -> Tuple[float, bool]:
        total_text = "".join(ch.content for ch in novel.chapters)
        total_chars = len(total_text)
        
        if total_chars == 0:
            return 0.0, False
        
        chinese_chars = sum(1 for c in total_text if '\u4e00' <= c <= '\u9fff')
        chinese_ratio = chinese_chars / total_chars
        
        encoding_ratio = raw_encoding_issues / max(total_chars, 1)
        
        score = 100.0
        
        if total_chars < self.QUALITY_STANDARDS["min_total_chars"]:
            score -= 30
        
        if chinese_ratio < self.QUALITY_STANDARDS["min_chinese_ratio"]:
            score -= 20
        
        if encoding_ratio > self.QUALITY_STANDARDS["max_encoding_issues_ratio"]:
            score -= 30
        
        short_chapters = sum(1 for ch in novel.chapters if ch.char_count < self.QUALITY_STANDARDS["min_chapter_chars"])
        if short_chapters > len(novel.chapters) * 0.3:
            score -= 10
        
        passed = score >= 60
        return round(score, 1), passed
    
    def process_file(self, filepath: Path) -> Optional[ProcessedNovel]:
        logger.info(f"处理文件: {filepath.name}")
        
        encodings = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'utf-16']
        text = None
        used_encoding = "utf-8"
        
        for enc in encodings:
            try:
                with open(filepath, 'r', encoding=enc) as f:
                    text = f.read()
                used_encoding = enc
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        
        if text is None:
            logger.error(f"无法解码文件: {filepath.name}")
            return None
        
        text, _ = self.clean_gutenberg_headers(text)
        
        raw_encoding_issues = text.count('\ufffd')
        
        text = self.clean_text(text)
        
        title = self.clean_text(filepath.stem.replace("_完整版", "").replace("_", " "), convert_t2s=True)
        author = ""
        
        author_match = re.search(r'作者[：:]\s*(.+)', text[:500])
        if author_match:
            author = author_match.group(1).strip()
        
        chapters = self.split_chapters(text)
        
        novel = ProcessedNovel(
            title=title,
            author=author,
            source_file=str(filepath),
            total_chars=len(text),
            total_chapters=len(chapters),
            chapters=chapters,
            encoding=used_encoding,
        )
        
        quality_score, quality_passed = self.validate_quality(novel, raw_encoding_issues)
        novel.quality_score = quality_score
        novel.quality_passed = quality_passed
        
        logger.info(f"  章节数: {novel.total_chapters}, 字符数: {novel.total_chars:,}, 质量: {quality_score}")
        
        return novel
    
    def process_all(self) -> List[ProcessedNovel]:
        txt_files = sorted(self.novels_dir.glob("*.txt"))
        logger.info(f"发现 {len(txt_files)} 个小说文件")
        
        for filepath in txt_files:
            novel = self.process_file(filepath)
            if novel:
                self.processed_novels.append(novel)
        
        self._save_processed_data()
        return self.processed_novels
    
    def _save_processed_data(self):
        for novel in self.processed_novels:
            output_path = self.output_dir / f"{novel.title}_预处理.json"
            
            data = {
                "title": novel.title,
                "author": novel.author,
                "source_file": novel.source_file,
                "total_chars": novel.total_chars,
                "total_chapters": novel.total_chapters,
                "encoding": novel.encoding,
                "quality_score": novel.quality_score,
                "quality_passed": novel.quality_passed,
                "chapters": [
                    {
                        "chapter_id": ch.chapter_id,
                        "title": ch.title,
                        "content": ch.content,
                        "start_pos": ch.start_pos,
                        "end_pos": ch.end_pos,
                        "char_count": ch.char_count,
                    }
                    for ch in novel.chapters
                ]
            }
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"已保存: {output_path}")
        
        summary_path = self.output_dir / "预处理摘要.json"
        summary = {
            "total_novels": len(self.processed_novels),
            "total_chars": sum(n.total_chars for n in self.processed_novels),
            "novels": [
                {
                    "title": n.title,
                    "chapters": n.total_chapters,
                    "chars": n.total_chars,
                    "quality": n.quality_score,
                    "passed": n.quality_passed,
                }
                for n in self.processed_novels
            ]
        }
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    from config import NOVELS_DIR, PROCESSED_NOVELS_DIR
    
    preprocessor = NovelPreprocessor(NOVELS_DIR, PROCESSED_NOVELS_DIR)
    novels = preprocessor.process_all()
    
    print(f"\n预处理完成: {len(novels)} 本小说")
    for n in novels:
        print(f"  {n.title}: {n.total_chapters}章, {n.total_chars:,}字, 质量={n.quality_score}")
