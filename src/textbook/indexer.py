"""
教材索引构建模块

功能：
1. 读取PDF_text目录下所有提取文本文件
2. 文本分块与元数据标注
3. 构建BM25索引
4. 构建语义索引（可选）
"""
import json
import logging
import re
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TextbookChunk:
    chunk_id: int
    filename: str
    subject: str
    grade: str
    publisher: str
    page_range: str
    content: str
    char_count: int
    chunk_type: str = "text"
    image_paths: List[str] = field(default_factory=list)
    source_page: int = 0


from src.multimodal.image_processor import ImageDescription


class TextbookIndexer:

    def __init__(self, pdf_text_dir: str, index_dir: str, chunk_size: int = 800, chunk_overlap: int = 100):
        self.pdf_text_dir = Path(pdf_text_dir)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.chunks: List[TextbookChunk] = []
        self.corpus: List[str] = []
        self.metadata: List[Dict] = []

        self.bm25_retriever = None
        self.semantic_retriever = None

    def _parse_path_info(self, txt_path: Path) -> Dict:
        try:
            relative = txt_path.relative_to(self.pdf_text_dir)
            parts = relative.parts

            grade = parts[0] if len(parts) > 1 else "未分类"
            subject = parts[1] if len(parts) > 2 else "未分类"
            publisher = parts[2] if len(parts) > 3 else "未分类"

            grade = re.sub(r'[\\/*?:"<>|]', '_', grade)
            subject = re.sub(r'[\\/*?:"<>|]', '_', subject)
            publisher = re.sub(r'[\\/*?:"<>|]', '_', publisher)

            filename = txt_path.stem.replace("_提取文本", "")

            return {
                "filename": filename,
                "grade": grade,
                "subject": subject,
                "publisher": publisher,
            }
        except ValueError:
            return {
                "filename": txt_path.stem,
                "grade": "未分类",
                "subject": "未分类",
                "publisher": "未分类",
            }

    def _clean_text(self, text: str) -> str:
        from src.common.text_processor import TextProcessor
        tp = TextProcessor()
        return tp.clean_text(text, convert_t2s=True)

    def _chunk_text(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]

        chunks = []
        current_chunk = ""

        for para in paragraphs:
            if len(current_chunk) + len(para) <= self.chunk_size:
                current_chunk += para + "\n"
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())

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
                    chunks.extend(sub_chunks[:-1])
                    current_chunk = sub_chunks[-1] if sub_chunks else ""

        if current_chunk:
            chunks.append(current_chunk.strip())

        return [c for c in chunks if c]

    def load_text_files(self) -> List[Dict]:
        txt_files = list(self.pdf_text_dir.rglob("*_提取文本.txt"))
        logger.info(f"发现 {len(txt_files)} 个提取文本文件")

        textbooks = []
        for f in sorted(txt_files):
            try:
                with open(f, 'r', encoding='utf-8', errors='ignore') as file:
                    content = file.read()

                path_info = self._parse_path_info(f)
                content = self._clean_text(content)

                if len(content) < 50:
                    continue

                textbooks.append({
                    "filepath": str(f),
                    "content": content,
                    **path_info,
                })
            except Exception as e:
                logger.warning(f"读取失败 {f.name}: {e}")

        logger.info(f"成功加载 {len(textbooks)} 个教材文本")
        return textbooks

    def build_chunks(self, textbooks: List[Dict]) -> List[TextbookChunk]:
        chunks = []
        chunk_id = 0

        for tb in textbooks:
            text_chunks = self._chunk_text(tb["content"])

            for i, chunk_content in enumerate(text_chunks):
                page_range = f"片段{i+1}/{len(text_chunks)}"

                chunks.append(TextbookChunk(
                    chunk_id=chunk_id,
                    filename=tb["filename"],
                    subject=tb["subject"],
                    grade=tb["grade"],
                    publisher=tb["publisher"],
                    page_range=page_range,
                    content=chunk_content,
                    char_count=len(chunk_content),
                ))
                chunk_id += 1

        return chunks

    def build_bm25_index(self):
        from src.common.bm25_retriever import BM25Retriever

        self.bm25_retriever = BM25Retriever()
        self.bm25_retriever.build_index(self.corpus, self.metadata)

        logger.info(f"教材BM25索引构建完成: {len(self.corpus)} 个文档片段")

    def build_semantic_index(self, secret_id: str = None, secret_key: str = None):
        from src.common.semantic_retriever import SemanticRetriever

        self.semantic_retriever = SemanticRetriever(secret_id=secret_id, secret_key=secret_key)

        if self.semantic_retriever.api_available:
            self.semantic_retriever.build_index(self.corpus, self.metadata)
            logger.info("教材语义索引构建完成")
        else:
            logger.warning("语义检索API不可用，跳过语义索引构建")
            self.semantic_retriever = None

    def build_all_indexes(self, secret_id: str = None, secret_key: str = None,
                          image_desc_dir: str = None):
        textbooks = self.load_text_files()
        logger.info(f"加载 {len(textbooks)} 本教材文本")

        self.chunks = self.build_chunks(textbooks)

        if image_desc_dir:
            image_chunks = self._load_and_build_image_chunks(image_desc_dir)
            self.chunks.extend(image_chunks)
            logger.info(f"添加 {len(image_chunks)} 个图片描述chunk")

        self.corpus = [ch.content for ch in self.chunks]
        self.metadata = [
            {
                "source": ch.filename,
                "subject": ch.subject,
                "grade": ch.grade,
                "publisher": ch.publisher,
                "page_range": ch.page_range,
                "chunk_id": ch.chunk_id,
                "char_count": ch.char_count,
                "chunk_type": ch.chunk_type,
                "image_paths": ch.image_paths,
                "source_page": ch.source_page,
            }
            for ch in self.chunks
        ]

        logger.info(f"共 {len(self.chunks)} 个索引片段 "
                    f"(文本{sum(1 for c in self.chunks if c.chunk_type=='text')}"
                    f"+图片{sum(1 for c in self.chunks if c.chunk_type!='text')})")

        self.build_bm25_index()
        self.build_semantic_index(secret_id, secret_key)

        self.save_indexes()

        return {
            "total_chunks": len(self.chunks),
            "total_textbooks": len(textbooks),
            "bm25_built": self.bm25_retriever is not None,
            "semantic_built": self.semantic_retriever is not None,
        }

    def _load_and_build_image_chunks(self, desc_dir: str) -> List[TextbookChunk]:
        desc_path = Path(desc_dir)
        if not desc_path.exists():
            logger.warning(f"图片描述目录不存在: {desc_dir}")
            return []

        all_descriptions = []
        for json_file in desc_path.rglob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    all_descriptions.extend(data)
            except Exception as e:
                logger.warning(f"加载图片描述失败 {json_file}: {e}")

        if not all_descriptions:
            return []

        chunks = []
        chunk_id = len(self.chunks)

        for desc in all_descriptions:
            description = desc.get("description", "")
            if not description or not description.strip():
                continue

            source_pdf = desc.get("source_pdf", "未知")
            source_page = desc.get("source_page", 0)
            image_type = desc.get("image_type", "embedded")
            image_path = desc.get("image_path", "")

            chunk_type = "page_render" if image_type == "rendered" else "image_desc"
            page_range = f"第{source_page}页图片" if source_page else "图片"

            chunks.append(TextbookChunk(
                chunk_id=chunk_id,
                filename=source_pdf,
                subject=desc.get("subject", ""),
                grade=desc.get("grade", ""),
                publisher=desc.get("publisher", ""),
                page_range=page_range,
                content=description,
                char_count=len(description),
                chunk_type=chunk_type,
                image_paths=[image_path] if image_path else [],
                source_page=source_page,
            ))
            chunk_id += 1

        return chunks

    def save_indexes(self):
        bm25_path = self.index_dir / "textbook_bm25_index.pkl"
        semantic_path = self.index_dir / "textbook_semantic_index.pkl"

        if self.bm25_retriever:
            self.bm25_retriever.save_index(str(bm25_path))

        if self.semantic_retriever:
            self.semantic_retriever.save_index(str(semantic_path))

        chunks_path = self.index_dir / "textbook_chunks.json"
        chunks_data = [
            {
                "chunk_id": ch.chunk_id,
                "filename": ch.filename,
                "subject": ch.subject,
                "grade": ch.grade,
                "publisher": ch.publisher,
                "page_range": ch.page_range,
                "content": ch.content,
                "char_count": ch.char_count,
                "chunk_type": ch.chunk_type,
                "image_paths": ch.image_paths,
                "source_page": ch.source_page,
            }
            for ch in self.chunks
        ]
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)

        logger.info(f"教材索引已保存至: {self.index_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    from config import PDF_TEXT_DIR, INDEX_DIR

    indexer = TextbookIndexer(PDF_TEXT_DIR, INDEX_DIR)
    result = indexer.build_all_indexes()

    print(f"\n教材索引构建完成: {result}")
