"""
教材PDF分类与内容提取模块

功能：
1. PDF类型检测（文字型 vs 图片型）
2. 目录重构（PDF_text / PDF_pic）
3. 文字型PDF内容提取（文字、图片、表格）
4. 提取完整性验证与质量评估
"""
import re
import json
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import fitz
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("PyMuPDF未安装，PDF处理功能不可用。请安装: pip install PyMuPDF")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    logger.warning("pdfplumber未安装，表格提取功能不可用。请安装: pip install pdfplumber")


@dataclass
class PDFInfo:
    filepath: str
    filename: str
    file_size: int
    page_count: int
    is_text_pdf: bool
    text_ratio: float
    subject: str
    grade: str
    publisher: str
    destination_dir: str


class TextbookProcessor:
    
    MIN_TEXT_PER_PAGE = 50
    
    def __init__(self, source_dir: str, output_base: str):
        self.source_dir = Path(source_dir)
        self.output_base = Path(output_base)
        self.pdf_text_dir = self.output_base / "PDF_text"
        self.pdf_pic_dir = self.output_base / "PDF_pic"
        self.pdf_text_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_pic_dir.mkdir(parents=True, exist_ok=True)
        
        self.pdf_info_list: List[PDFInfo] = []
        self.extraction_results: List[Dict] = []
    
    def detect_pdf_type(self, pdf_path: Path) -> Tuple[bool, float]:
        if not PYMUPDF_AVAILABLE:
            return False, 0.0
        
        try:
            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)
            
            if total_pages == 0:
                doc.close()
                return False, 0.0
            
            sample_pages = min(10, total_pages)
            total_text_len = 0
            
            for i in range(sample_pages):
                page = doc[i]
                text = page.get_text().strip()
                total_text_len += len(text)
            
            doc.close()
            
            avg_text_per_page = total_text_len / sample_pages
            text_ratio = avg_text_per_page / 1000.0
            
            is_text = avg_text_per_page >= self.MIN_TEXT_PER_PAGE
            
            return is_text, round(text_ratio, 3)
            
        except Exception as e:
            logger.warning(f"PDF检测失败 {pdf_path.name}: {e}")
            return False, 0.0
    
    def parse_path_info(self, pdf_path: Path) -> Tuple[str, str, str]:
        try:
            relative = pdf_path.relative_to(self.source_dir)
            parts = relative.parts
            
            grade = parts[0] if len(parts) > 1 else "未分类"
            subject = parts[1] if len(parts) > 2 else "未分类"
            publisher = parts[2] if len(parts) > 3 else "未分类"
            
            grade = re.sub(r'[\\/*?:"<>|]', '_', grade)
            subject = re.sub(r'[\\/*?:"<>|]', '_', subject)
            publisher = re.sub(r'[\\/*?:"<>|]', '_', publisher)
            
            return grade, subject, publisher
        except ValueError:
            return "未分类", "未分类", "未分类"
    
    def classify_and_move(self):
        pdf_files = list(self.source_dir.rglob("*.pdf"))
        logger.info(f"发现 {len(pdf_files)} 个PDF文件")
        
        text_count = 0
        pic_count = 0
        
        for i, pdf_path in enumerate(pdf_files, 1):
            if i % 50 == 0 or i == 1:
                logger.info(f"处理进度: {i}/{len(pdf_files)}")
            
            is_text, text_ratio = self.detect_pdf_type(pdf_path)
            grade, subject, publisher = self.parse_path_info(pdf_path)
            
            if is_text:
                dest_base = self.pdf_text_dir
                text_count += 1
            else:
                dest_base = self.pdf_pic_dir
                pic_count += 1
            
            dest_dir = dest_base / grade / subject / publisher
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            dest_path = dest_dir / pdf_path.name
            
            if dest_path.exists() and dest_path != pdf_path:
                info = PDFInfo(
                    filepath=str(dest_path),
                    filename=pdf_path.name,
                    file_size=pdf_path.stat().st_size if pdf_path.exists() else 0,
                    page_count=0,
                    is_text_pdf=is_text,
                    text_ratio=text_ratio,
                    subject=subject,
                    grade=grade,
                    publisher=publisher,
                    destination_dir=str(dest_dir.relative_to(self.output_base)),
                )
                self.pdf_info_list.append(info)
                continue
            
            try:
                if not dest_path.exists():
                    shutil.copy2(str(pdf_path), str(dest_path))
            except Exception as e:
                logger.warning(f"复制失败 {pdf_path.name}: {e}")
                continue
            
            info = PDFInfo(
                filepath=str(dest_path),
                filename=pdf_path.name,
                file_size=pdf_path.stat().st_size,
                page_count=0,
                is_text_pdf=is_text,
                text_ratio=text_ratio,
                subject=subject,
                grade=grade,
                publisher=publisher,
                destination_dir=str(dest_dir.relative_to(self.output_base)),
            )
            self.pdf_info_list.append(info)
        
        logger.info(f"分类完成: 文字型PDF={text_count}, 图片型PDF={pic_count}")
        
        self._save_classification_report(text_count, pic_count)
        
        return text_count, pic_count
    
    def extract_images_from_pdf(self, pdf_path: Path, output_dir: Path) -> Tuple[int, List[str]]:
        if not PYMUPDF_AVAILABLE:
            return 0, []
        
        saved_images = []
        
        try:
            doc = fitz.open(str(pdf_path))
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                images = page.get_images(full=True)
                
                for img_idx, img_info in enumerate(images):
                    xref = img_info[0]
                    
                    try:
                        base_image = doc.extract_image(xref)
                        if base_image is None:
                            continue
                        
                        image_bytes = base_image["image"]
                        image_ext = base_image.get("ext", "png")
                        
                        if len(image_bytes) < 500:
                            continue
                        
                        img_filename = f"{pdf_path.stem}_p{page_num+1}_img{img_idx+1}.{image_ext}"
                        img_path = output_dir / img_filename
                        
                        with open(img_path, 'wb') as f:
                            f.write(image_bytes)
                        
                        saved_images.append(str(img_path))
                    except Exception as e:
                        logger.debug(f"图片提取失败 xref={xref}: {e}")
                        continue
            
            doc.close()
        except Exception as e:
            logger.warning(f"图片提取异常 {pdf_path.name}: {e}")
        
        return len(saved_images), saved_images
    
    def extract_tables_from_pdf(self, pdf_path: Path, output_dir: Path) -> Tuple[int, List[str]]:
        if not PDFPLUMBER_AVAILABLE:
            return 0, []
        
        saved_tables = []
        
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    
                    for table_idx, table in enumerate(tables):
                        if not table or len(table) < 2:
                            continue
                        
                        table_filename = f"{pdf_path.stem}_p{page_num+1}_table{table_idx+1}.csv"
                        table_path = output_dir / table_filename
                        
                        with open(table_path, 'w', encoding='utf-8-sig') as f:
                            for row in table:
                                cleaned_row = [
                                    str(cell).replace('\n', ' ').strip() if cell else ""
                                    for cell in row
                                ]
                                f.write(",".join(cleaned_row) + "\n")
                        
                        saved_tables.append(str(table_path))
        except Exception as e:
            logger.debug(f"表格提取异常 {pdf_path.name}: {e}")
        
        return len(saved_tables), saved_tables
    
    def extract_text_from_pdf(self, pdf_path: Path, output_dir: Path = None) -> Dict:
        if not PYMUPDF_AVAILABLE:
            return {"status": "error", "error": "PyMuPDF未安装"}
        
        try:
            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)
            
            all_text = []
            images_count = 0
            
            for page_num in range(total_pages):
                page = doc[page_num]
                
                text = page.get_text("text")
                all_text.append(text)
                
                images = page.get_images(full=True)
                images_count += len(images)
            
            doc.close()
            
            full_text = "\n".join(all_text)
            clean_text = self._clean_extracted_text(full_text)
            
            extracted_images = 0
            image_paths = []
            if output_dir:
                img_dir = output_dir / "images"
                img_dir.mkdir(parents=True, exist_ok=True)
                extracted_images, image_paths = self.extract_images_from_pdf(pdf_path, img_dir)
            
            extracted_tables = 0
            table_paths = []
            if output_dir:
                tbl_dir = output_dir / "tables"
                tbl_dir.mkdir(parents=True, exist_ok=True)
                extracted_tables, table_paths = self.extract_tables_from_pdf(pdf_path, tbl_dir)
            
            quality = self._assess_extraction_quality(
                clean_text, total_pages, images_count, extracted_images, extracted_tables
            )
            
            return {
                "status": "success",
                "filename": pdf_path.name,
                "total_pages": total_pages,
                "total_chars": len(clean_text),
                "images_count": images_count,
                "extracted_images": extracted_images,
                "tables_count": extracted_tables,
                "image_paths": image_paths,
                "table_paths": table_paths,
                "quality": quality,
                "text": clean_text,
            }
            
        except Exception as e:
            return {"status": "error", "filename": pdf_path.name, "error": str(e)}
    
    def _assess_extraction_quality(self, text: str, pages: int,
                                    total_images: int, extracted_images: int,
                                    extracted_tables: int) -> Dict:
        chars_per_page = len(text) / max(pages, 1)
        
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        chinese_ratio = chinese_chars / max(len(text), 1)
        
        garbled_chars = len(re.findall(r'[\ufffd\ufffe\uffff]', text))
        garbled_ratio = garbled_chars / max(len(text), 1)
        
        image_extraction_rate = extracted_images / max(total_images, 1)
        
        text_completeness = min(chars_per_page / 200.0, 1.0)
        
        quality_score = (
            text_completeness * 0.4 +
            chinese_ratio * 0.2 +
            (1 - garbled_ratio) * 0.2 +
            image_extraction_rate * 0.1 +
            min(extracted_tables / max(pages * 0.1, 1), 1.0) * 0.1
        ) * 100
        
        return {
            "chars_per_page": round(chars_per_page, 1),
            "chinese_ratio": round(chinese_ratio, 3),
            "garbled_ratio": round(garbled_ratio, 4),
            "image_extraction_rate": round(image_extraction_rate, 3),
            "text_completeness": round(text_completeness, 3),
            "quality_score": round(quality_score, 1),
            "quality_level": "优秀" if quality_score >= 80 else "良好" if quality_score >= 60 else "一般" if quality_score >= 40 else "较差",
        }
    
    def _clean_extracted_text(self, text: str) -> str:
        from src.common.text_processor import TextProcessor
        tp = TextProcessor()
        return tp.clean_text(text, convert_t2s=True)
    
    def extract_all_text_pdfs(self) -> List[Dict]:
        text_pdfs = [info for info in self.pdf_info_list if info.is_text_pdf]
        logger.info(f"开始提取 {len(text_pdfs)} 个文字型PDF的内容")
        
        results = []
        success_count = 0
        fail_count = 0
        
        for i, info in enumerate(text_pdfs, 1):
            if i % 20 == 0 or i == 1:
                logger.info(f"提取进度: {i}/{len(text_pdfs)}")
            
            pdf_path = Path(info.filepath)
            if not pdf_path.exists():
                continue
            
            output_dir = pdf_path.parent / (pdf_path.stem + "_提取内容")
            
            result = self.extract_text_from_pdf(pdf_path, output_dir)
            
            if result["status"] == "success":
                success_count += 1
                
                text_dir = Path(info.filepath).parent
                text_filename = pdf_path.stem + "_提取文本.txt"
                text_path = text_dir / text_filename
                
                with open(text_path, 'w', encoding='utf-8') as f:
                    f.write(result["text"])
                
                result["output_file"] = str(text_path)
            else:
                fail_count += 1
            
            results.append(result)
        
        logger.info(f"提取完成: 成功={success_count}, 失败={fail_count}")
        
        self._save_extraction_report(results, success_count, fail_count)
        
        return results
    
    def _save_classification_report(self, text_count: int, pic_count: int):
        report_path = self.output_base / "PDF分类报告.json"
        report = {
            "total_files": len(self.pdf_info_list),
            "text_pdf_count": text_count,
            "picture_pdf_count": pic_count,
            "classification_details": [
                {
                    "filename": info.filename,
                    "is_text_pdf": info.is_text_pdf,
                    "text_ratio": info.text_ratio,
                    "grade": info.grade,
                    "subject": info.subject,
                    "publisher": info.publisher,
                    "destination": info.destination_dir,
                }
                for info in self.pdf_info_list
            ]
        }
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    
    def _save_extraction_report(self, results: List[Dict], success: int, fail: int):
        report_path = self.output_base / "PDF提取报告.json"
        
        quality_scores = []
        for r in results:
            if r["status"] == "success" and "quality" in r:
                quality_scores.append(r["quality"]["quality_score"])
        
        avg_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0
        
        total_images = sum(r.get("images_count", 0) for r in results if r["status"] == "success")
        extracted_images = sum(r.get("extracted_images", 0) for r in results if r["status"] == "success")
        total_tables = sum(r.get("tables_count", 0) for r in results if r["status"] == "success")
        
        report = {
            "total_processed": len(results),
            "success_count": success,
            "fail_count": fail,
            "success_rate": f"{success/len(results)*100:.1f}%" if results else "0%",
            "quality_metrics": {
                "avg_quality_score": round(avg_quality, 1),
                "total_images_in_pdfs": total_images,
                "extracted_images": extracted_images,
                "image_extraction_rate": f"{extracted_images/max(total_images,1)*100:.1f}%",
                "extracted_tables": total_tables,
            },
            "details": [
                {
                    "filename": r.get("filename", "unknown"),
                    "status": r["status"],
                    "total_pages": r.get("total_pages", 0),
                    "total_chars": r.get("total_chars", 0),
                    "images_count": r.get("images_count", 0),
                    "extracted_images": r.get("extracted_images", 0),
                    "tables_count": r.get("tables_count", 0),
                    "quality": r.get("quality", {}),
                    "output_file": r.get("output_file", ""),
                    "error": r.get("error", ""),
                }
                for r in results
            ]
        }
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    from config import CHINATEXTBOOK_DIR, TEXTBOOKS_DIR
    
    processor = TextbookProcessor(CHINATEXTBOOK_DIR, TEXTBOOKS_DIR)
    
    text_count, pic_count = processor.classify_and_move()
    print(f"\nPDF分类: 文字型={text_count}, 图片型={pic_count}")
    
    if text_count > 0:
        results = processor.extract_all_text_pdfs()
        print(f"文本提取: 成功={sum(1 for r in results if r['status']=='success')}, 失败={sum(1 for r in results if r['status']=='error')}")
