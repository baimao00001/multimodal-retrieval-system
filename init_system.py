"""
项目初始化与索引构建脚本

执行流程：
1. 小说数据预处理
2. 小说索引构建
3. 教材PDF分类与提取
4. 教材索引构建
5. 图片提取与VLM描述生成
6. 多模态索引重建
"""
import sys
import logging
from pathlib import Path
from config import CHINATEXTBOOK_DIR, PDF_TEXT_DIR, PROCESSED_NOVELS_DIR, INDEX_DIR, NOVELS_DIR, TEXTBOOKS_DIR

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(str(PROJECT_ROOT / "init.log"), encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def step1_novel_preprocess():
    logger.info("=" * 60)
    logger.info("步骤1: 小说数据预处理")
    logger.info("=" * 60)
    
    from src.novel.preprocessor import NovelPreprocessor
    
    novels_dir = Path(NOVELS_DIR)
    output_dir = Path(PROCESSED_NOVELS_DIR)
    
    preprocessor = NovelPreprocessor(str(novels_dir), str(output_dir))
    novels = preprocessor.process_all()
    
    logger.info(f"预处理完成: {len(novels)} 本小说")
    for n in novels:
        logger.info(f"  {n.title}: {n.total_chapters}章, {n.total_chars:,}字, 质量={n.quality_score}")
    
    return novels


def step2_novel_index():
    logger.info("\n" + "=" * 60)
    logger.info("步骤2: 小说索引构建")
    logger.info("=" * 60)
    
    from src.novel.indexer import NovelIndexer
    
    processed_dir = Path(PROCESSED_NOVELS_DIR)
    index_dir = Path(INDEX_DIR)
    
    indexer = NovelIndexer(str(processed_dir), str(index_dir))
    result = indexer.build_all_indexes()
    
    logger.info(f"索引构建完成: {result}")
    return result


def step3_textbook_classify():
    logger.info("\n" + "=" * 60)
    logger.info("步骤3: 教材PDF分类与提取")
    logger.info("=" * 60)
    
    try:
        from src.textbook.processor import TextbookProcessor, PYMUPDF_AVAILABLE
        
        if not PYMUPDF_AVAILABLE:
            logger.warning("PyMuPDF未安装，跳过教材处理。安装命令: pip install PyMuPDF")
            return None
        
        source_dir = Path(CHINATEXTBOOK_DIR)
        output_base = Path(TEXTBOOKS_DIR)
        
        if not source_dir.exists():
            logger.warning("教材目录不存在，跳过")
            return None
        
        processor = TextbookProcessor(str(source_dir), str(output_base))
        text_count, pic_count = processor.classify_and_move()
        logger.info(f"PDF分类: 文字型={text_count}, 图片型={pic_count}")
        
        existing_txt = len(list(Path(PDF_TEXT_DIR).rglob("*_提取文本.txt")))
        
        if text_count > 0 and existing_txt < text_count:
            results = processor.extract_all_text_pdfs()
            success = sum(1 for r in results if r['status'] == 'success')
            logger.info(f"文本提取: 成功={success}/{len(results)}")
        elif existing_txt > 0:
            logger.info(f"已存在 {existing_txt} 个提取文本文件，跳过提取")
        
        return {"text_count": text_count, "pic_count": pic_count}
        
    except Exception as e:
        logger.error(f"教材处理失败: {e}")
        return None


def step4_textbook_index():
    logger.info("\n" + "=" * 60)
    logger.info("步骤4: 教材索引构建")
    logger.info("=" * 60)
    
    try:
        from src.textbook.indexer import TextbookIndexer
        
        pdf_text_dir = Path(PDF_TEXT_DIR)
        index_dir = Path(INDEX_DIR)
        
        if not pdf_text_dir.exists():
            logger.warning("教材文本目录不存在，跳过索引构建")
            return None
        
        txt_files = list(pdf_text_dir.rglob("*_提取文本.txt"))
        if not txt_files:
            logger.warning("未找到提取文本文件，跳过索引构建")
            return None
        
        image_desc_dir = str(Path(TEXTBOOKS_DIR) / "image_descriptions")
        
        indexer = TextbookIndexer(str(pdf_text_dir), str(index_dir))
        result = indexer.build_all_indexes(image_desc_dir=image_desc_dir)
        
        logger.info(f"教材索引构建完成: {result}")
        return result
        
    except Exception as e:
        logger.error(f"教材索引构建失败: {e}")
        return None


def step5_image_extraction():
    logger.info("\n" + "=" * 60)
    logger.info("步骤5: 图片提取与VLM描述生成")
    logger.info("=" * 60)
    
    try:
        from src.multimodal.image_processor import ImageProcessor
        
        textbooks_dir = Path(TEXTBOOKS_DIR)
        pdf_text_dir = Path(PDF_TEXT_DIR)
        pdf_pic_dir = textbooks_dir / "PDF_pic"
        images_dir = textbooks_dir / "images"
        page_renders_dir = textbooks_dir / "page_renders"
        desc_dir = textbooks_dir / "image_descriptions"
        
        processor = ImageProcessor(max_workers=10)
        
        all_image_infos = []
        
        if pdf_text_dir.exists():
            logger.info("提取文字型PDF中的嵌入图片(>=10KB, 每页最多3张)...")
            for pdf_file in pdf_text_dir.rglob("*.pdf"):
                try:
                    rel = pdf_file.relative_to(pdf_text_dir)
                    parts = rel.parts
                    grade = parts[0] if len(parts) > 1 else ""
                    subject = parts[1] if len(parts) > 2 else ""
                    publisher = parts[2] if len(parts) > 3 else ""
                    
                    out_dir = images_dir / subject / grade / publisher
                    result = processor.extract_images_with_mapping(
                        pdf_file, out_dir, grade=grade, subject=subject,
                        publisher=publisher, min_bytes=10240, max_per_page=3
                    )
                    all_image_infos.extend(result.get("image_mapping", []))
                except Exception as e:
                    logger.warning(f"图片提取失败 {pdf_file.name}: {e}")
            logger.info(f"文字型PDF图片提取完成: {len(all_image_infos)}张")
        
        if pdf_pic_dir.exists():
            logger.info("渲染图片型PDF页面(每2页采样1页)...")
            sample_rate = 2
            for pdf_file in pdf_pic_dir.rglob("*.pdf"):
                try:
                    rel = pdf_file.relative_to(pdf_pic_dir)
                    parts = rel.parts
                    grade = parts[0] if len(parts) > 1 else ""
                    subject = parts[1] if len(parts) > 2 else ""
                    publisher = parts[2] if len(parts) > 3 else ""
                    
                    out_dir = page_renders_dir / subject / grade / publisher
                    result = processor.render_pages_from_image_pdf(
                        pdf_file, out_dir, dpi=200, sample_rate=sample_rate
                    )
                    for path in result.get("image_paths", []):
                        p = Path(path)
                        source_page = 0
                        import re
                        m = re.search(r'_p(\d+)', p.stem)
                        if m:
                            source_page = int(m.group(1))
                        all_image_infos.append({
                            "image_path": path,
                            "source_pdf": pdf_file.name,
                            "source_page": source_page,
                            "image_type": "rendered",
                            "subject": subject,
                            "grade": grade,
                            "publisher": publisher,
                        })
                except Exception as e:
                    logger.warning(f"页面渲染失败 {pdf_file.name}: {e}")
        
        if all_image_infos:
            filtered_infos = []
            for info in all_image_infos:
                if info.get("image_type") == "rendered":
                    filtered_infos.append(info)
                else:
                    p = Path(info["image_path"])
                    if p.exists() and p.stat().st_size >= 20480:
                        filtered_infos.append(info)
            logger.info(f"筛选后图片: {len(filtered_infos)}/{len(all_image_infos)}张(渲染页全部+嵌入图片>=20KB)")
            
            desc_file = desc_dir / "all_descriptions.json"
            descriptions = processor.batch_generate_descriptions(
                filtered_infos, str(desc_file)
            )
            logger.info(f"VLM描述生成完成: {len(descriptions)}条")
        else:
            logger.info("未找到需要处理的图片")
        
        return {"total_images": len(all_image_infos)}
        
    except Exception as e:
        logger.error(f"图片处理失败: {e}")
        return None


def step6_rebuild_multimodal_index():
    logger.info("\n" + "=" * 60)
    logger.info("步骤6: 多模态索引重建")
    logger.info("=" * 60)
    
    try:
        from src.textbook.indexer import TextbookIndexer
        
        pdf_text_dir = Path(PDF_TEXT_DIR)
        index_dir = Path(INDEX_DIR)
        image_desc_dir = str(Path(TEXTBOOKS_DIR) / "image_descriptions")
        
        if not pdf_text_dir.exists():
            logger.warning("教材文本目录不存在，跳过")
            return None
        
        indexer = TextbookIndexer(str(pdf_text_dir), str(index_dir))
        result = indexer.build_all_indexes(image_desc_dir=image_desc_dir)
        
        logger.info(f"多模态索引重建完成: {result}")
        return result
        
    except Exception as e:
        logger.error(f"多模态索引重建失败: {e}")
        return None


def main():
    logger.info("智能信息检索系统 - 初始化开始")
    logger.info(f"项目根目录: {PROJECT_ROOT}")
    
    novels = step1_novel_preprocess()
    index_result = step2_novel_index()
    textbook_result = step3_textbook_classify()
    textbook_index_result = step4_textbook_index()
    image_result = step5_image_extraction()
    multimodal_index_result = step6_rebuild_multimodal_index()
    
    logger.info("\n" + "=" * 60)
    logger.info("初始化完成!")
    logger.info("=" * 60)
    logger.info(f"小说: {len(novels)} 本已预处理并建立索引")
    logger.info(f"小说索引: {index_result}")
    if textbook_result:
        logger.info(f"教材: 文字型={textbook_result['text_count']}, 图片型={textbook_result['pic_count']}")
    if textbook_index_result:
        logger.info(f"教材索引: {textbook_index_result}")
    if image_result:
        logger.info(f"图片处理: {image_result['total_images']}张图片")
    if multimodal_index_result:
        logger.info(f"多模态索引: {multimodal_index_result}")
    logger.info("\n启动Web界面: streamlit run app.py")


if __name__ == "__main__":
    main()
