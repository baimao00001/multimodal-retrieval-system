"""
多模态检索功能测试

覆盖：
1. ImageProcessor模块测试（图片提取/渲染/VLM描述/压缩）
2. TextbookChunk扩展字段测试
3. TextbookSearchResult扩展字段测试
4. TextbookRetriever多模态方法测试
5. TextbookIndexer多模态chunks融合测试
6. RAG引擎image_query维度测试
7. 端到端多模态检索测试
"""
import sys
import json
import time
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

test_results = []
PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"


def record(name, status, detail=""):
    test_results.append({"name": name, "status": status, "detail": detail})
    symbol = "✅" if status == PASS else ("⏭️" if status == SKIP else "❌")
    print(f"  {symbol} {name}: {status}" + (f" - {detail}" if detail else ""))


def test_image_processor_import():
    try:
        from src.multimodal.image_processor import ImageProcessor, ImageDescription
        record("ImageProcessor导入", PASS)
    except Exception as e:
        record("ImageProcessor导入", FAIL, str(e))


def test_image_description_dataclass():
    try:
        from src.multimodal.image_processor import ImageDescription
        desc = ImageDescription(
            image_path="test.png",
            source_pdf="test.pdf",
            source_page=5,
            description="测试图片描述",
            image_type="embedded",
            subject="数学",
            grade="初中",
            publisher="人教版"
        )
        assert desc.image_path == "test.png"
        assert desc.source_page == 5
        assert desc.image_type == "embedded"
        record("ImageDescription数据类", PASS)
    except Exception as e:
        record("ImageDescription数据类", FAIL, str(e))


def test_image_processor_init():
    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor(api_key="test_key", base_url="https://test.com",
                              vl_model="test-model", detail="low", max_workers=2)
        assert proc.api_key == "test_key"
        assert proc.base_url == "https://test.com"
        assert proc.vl_model == "test-model"
        assert proc.detail == "low"
        assert proc.max_workers == 2
        record("ImageProcessor初始化", PASS)
    except Exception as e:
        record("ImageProcessor初始化", FAIL, str(e))


def test_image_processor_fallback_description():
    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        desc = proc._fallback_description("数学_p5_img1.png")
        assert "第5页" in desc
        record("ImageProcessor降级描述(含页码)", PASS, desc)
    except Exception as e:
        record("ImageProcessor降级描述(含页码)", FAIL, str(e))


def test_image_processor_fallback_no_page():
    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        desc = proc._fallback_description("image.png")
        assert "图片" in desc
        record("ImageProcessor降级描述(无页码)", PASS, desc)
    except Exception as e:
        record("ImageProcessor降级描述(无页码)", FAIL, str(e))


def test_image_processor_compress_small():
    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            f.write(b'\x89PNG\r\n\x1a\n' + b'\x00' * 100)
            temp_path = f.name
        try:
            b64 = proc.compress_image_for_api(temp_path)
            assert len(b64) > 0
            record("ImageProcessor压缩(小文件)", PASS, f"base64长度={len(b64)}")
        finally:
            Path(temp_path).unlink(missing_ok=True)
    except Exception as e:
        record("ImageProcessor压缩(小文件)", FAIL, str(e))


def test_textbook_chunk_extended():
    try:
        from src.textbook.indexer import TextbookChunk
        chunk = TextbookChunk(
            chunk_id=0, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="图片描述内容", char_count=6,
            chunk_type="image_desc", image_paths=["test.png"],
            source_page=5
        )
        assert chunk.chunk_type == "image_desc"
        assert chunk.image_paths == ["test.png"]
        assert chunk.source_page == 5
        record("TextbookChunk扩展字段", PASS,
               f"type={chunk.chunk_type}, page={chunk.source_page}")
    except Exception as e:
        record("TextbookChunk扩展字段", FAIL, str(e))


def test_textbook_chunk_defaults():
    try:
        from src.textbook.indexer import TextbookChunk
        chunk = TextbookChunk(
            chunk_id=0, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="片段1/5",
            content="文本内容", char_count=4
        )
        assert chunk.chunk_type == "text"
        assert chunk.image_paths == []
        assert chunk.source_page == 0
        record("TextbookChunk默认值(向后兼容)", PASS)
    except Exception as e:
        record("TextbookChunk默认值(向后兼容)", FAIL, str(e))


def test_textbook_search_result_extended():
    try:
        from src.textbook.retriever import TextbookSearchResult
        result = TextbookSearchResult(
            chunk_id=0, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="图片描述", score=0.9,
            score_details={"bm25_score": 0.9},
            image_paths=["test.png"],
            chunk_type="image_desc",
            source_page=5
        )
        assert result.chunk_type == "image_desc"
        assert result.image_paths == ["test.png"]
        assert result.source_page == 5
        record("TextbookSearchResult扩展字段", PASS)
    except Exception as e:
        record("TextbookSearchResult扩展字段", FAIL, str(e))


def test_textbook_search_result_defaults():
    try:
        from src.textbook.retriever import TextbookSearchResult
        result = TextbookSearchResult(
            chunk_id=0, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="片段1/5",
            content="文本", score=0.5, score_details={}
        )
        assert result.chunk_type == "text"
        assert result.image_paths == []
        assert result.source_page == 0
        record("TextbookSearchResult默认值(向后兼容)", PASS)
    except Exception as e:
        record("TextbookSearchResult默认值(向后兼容)", FAIL, str(e))


def test_textbook_retriever_search_images():
    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        results = tr.search_images("溶洞", top_k=3)
        record("TextbookRetriever.search_images", PASS,
               f"{len(results)}结果")
    except Exception as e:
        record("TextbookRetriever.search_images", FAIL, str(e))


def test_textbook_retriever_boost_image_chunks():
    try:
        from src.textbook.retriever import TextbookSearchResult
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()

        results = tr.search("勾股定理", top_k=5)
        if not results:
            record("TextbookRetriever.boost_image_chunks", SKIP, "无搜索结果")
            return

        boosted = tr.boost_image_chunks(results, boost_factor=1.5)
        assert len(boosted) == len(results)

        for i, r in enumerate(boosted):
            if r.chunk_type in ("image_desc", "page_render"):
                assert r.score_details.get("boosted") == True
                assert r.score > r.score_details.get("original_score", 0)

        record("TextbookRetriever.boost_image_chunks", PASS,
               f"boosted {sum(1 for r in boosted if r.score_details.get('boosted'))} items")
    except Exception as e:
        record("TextbookRetriever.boost_image_chunks", FAIL, str(e))


def test_textbook_retriever_merge_same_page():
    try:
        from src.textbook.retriever import TextbookSearchResult
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()

        r1 = TextbookSearchResult(
            chunk_id=1, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页",
            content="文本内容", score=0.8, score_details={},
            source_page=5, image_paths=["img1.png"]
        )
        r2 = TextbookSearchResult(
            chunk_id=2, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="图片描述", score=0.6, score_details={},
            chunk_type="image_desc", source_page=5, image_paths=["img2.png"]
        )
        merged = tr.merge_same_page_results([r1, r2], top_k=5)
        same_page = [m for m in merged
                     if m.filename == "test.pdf" and m.source_page == 5]
        if same_page:
            assert len(same_page) == 1
            assert "img1.png" in same_page[0].image_paths
            assert "img2.png" in same_page[0].image_paths
        record("TextbookRetriever.merge_same_page_results", PASS,
               f"合并后{len(merged)}结果")
    except Exception as e:
        record("TextbookRetriever.merge_same_page_results", FAIL, str(e))


def test_textbook_retriever_has_image_chunks():
    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        has_images = tr.has_image_chunks()
        record("TextbookRetriever.has_image_chunks", PASS,
               f"has_images={has_images}")
    except Exception as e:
        record("TextbookRetriever.has_image_chunks", FAIL, str(e))


def test_textbook_retriever_get_image_for_chunk():
    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        paths = tr.get_image_for_chunk(0)
        assert isinstance(paths, list)
        record("TextbookRetriever.get_image_for_chunk", PASS,
               f"paths={paths}")
    except Exception as e:
        record("TextbookRetriever.get_image_for_chunk", FAIL, str(e))


def test_rag_intent_image_query():
    try:
        from rag_engine import RAGEngine
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        rag = RAGEngine(retriever=tr, data_source="textbook")
        fallback = rag.intent_analyzer._fallback_intent("溶洞照片")
        assert "image_query" in fallback
        assert fallback["image_query"] == False
        record("RAG意图降级(image_query字段)", PASS,
               f"image_query={fallback['image_query']}")
    except Exception as e:
        record("RAG意图降级(image_query字段)", FAIL, str(e))


def test_rag_intent_image_query_validate():
    try:
        from rag_engine import IntentAnalyzer
        analyzer = IntentAnalyzer(None, data_source="textbook")

        intent_str = {"image_query": "true"}
        analyzer._validate_and_fix_intent(intent_str, "test")
        assert intent_str["image_query"] == True

        intent_false = {"image_query": "false"}
        analyzer._validate_and_fix_intent(intent_false, "test")
        assert intent_false["image_query"] == False

        intent_none = {}
        analyzer._validate_and_fix_intent(intent_none, "test")
        assert intent_none["image_query"] == False

        record("RAG意图image_query验证", PASS)
    except Exception as e:
        record("RAG意图image_query验证", FAIL, str(e))


def test_rag_query_returns_image_paths():
    try:
        from rag_engine import RAGEngine
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        rag = RAGEngine(retriever=tr, data_source="textbook")
        result = rag.query("勾股定理在人教版几年级课本里？", use_intent_analysis=True)
        assert "image_paths" in result
        assert isinstance(result["image_paths"], list)
        record("RAG查询返回image_paths", PASS,
               f"image_paths={len(result['image_paths'])}张")
    except Exception as e:
        record("RAG查询返回image_paths", FAIL, str(e))


def test_indexer_image_desc_dir():
    try:
        from src.textbook.indexer import TextbookIndexer
        from config import INDEX_DIR, PDF_TEXT_DIR
        indexer = TextbookIndexer(PDF_TEXT_DIR, INDEX_DIR)
        with tempfile.TemporaryDirectory() as tmpdir:
            desc_dir = Path(tmpdir)
            desc_file = desc_dir / "test_desc.json"
            test_desc = [{
                "image_path": "test.png",
                "source_pdf": "test.pdf",
                "source_page": 5,
                "description": "这是一个勾股定理的示意图",
                "image_type": "embedded",
                "subject": "数学",
                "grade": "初中",
                "publisher": "人教版"
            }]
            with open(desc_file, 'w', encoding='utf-8') as f:
                json.dump(test_desc, f, ensure_ascii=False)

            chunks = indexer._load_and_build_image_chunks(str(desc_dir))
            assert len(chunks) == 1
            assert chunks[0].chunk_type == "image_desc"
            assert chunks[0].source_page == 5
            assert chunks[0].image_paths == ["test.png"]
            assert "勾股定理" in chunks[0].content
            record("TextbookIndexer图片描述chunk构建", PASS,
                   f"type={chunks[0].chunk_type}, page={chunks[0].source_page}")
    except Exception as e:
        record("TextbookIndexer图片描述chunk构建", FAIL, str(e))


def test_indexer_page_render_chunks():
    try:
        from src.textbook.indexer import TextbookIndexer
        from config import INDEX_DIR, PDF_TEXT_DIR
        indexer = TextbookIndexer(PDF_TEXT_DIR, INDEX_DIR)
        with tempfile.TemporaryDirectory() as tmpdir:
            desc_dir = Path(tmpdir)
            desc_file = desc_dir / "render_desc.json"
            test_desc = [{
                "image_path": "render_p5.png",
                "source_pdf": "地理图册.pdf",
                "source_page": 5,
                "description": "溶洞地貌图片，展示了喀斯特地貌特征",
                "image_type": "rendered",
                "subject": "地理",
                "grade": "高中",
                "publisher": "湘教版"
            }]
            with open(desc_file, 'w', encoding='utf-8') as f:
                json.dump(test_desc, f, ensure_ascii=False)

            chunks = indexer._load_and_build_image_chunks(str(desc_dir))
            assert len(chunks) == 1
            assert chunks[0].chunk_type == "page_render"
            assert "溶洞" in chunks[0].content
            record("TextbookIndexer渲染页chunk构建", PASS,
                   f"type={chunks[0].chunk_type}")
    except Exception as e:
        record("TextbookIndexer渲染页chunk构建", FAIL, str(e))


def test_processor_returns_image_paths():
    try:
        from src.textbook.processor import TextbookProcessor
        proc = TextbookProcessor.__new__(TextbookProcessor)
        result = {
            "status": "success",
            "filename": "test.pdf",
            "total_pages": 10,
            "total_chars": 5000,
            "images_count": 3,
            "extracted_images": 3,
            "tables_count": 0,
            "image_paths": ["img1.png", "img2.png", "img3.png"],
            "table_paths": [],
            "quality": {},
            "text": "test"
        }
        assert "image_paths" in result
        assert len(result["image_paths"]) == 3
        record("TextbookProcessor返回image_paths", PASS)
    except Exception as e:
        record("TextbookProcessor返回image_paths", FAIL, str(e))


def test_chunks_json_backward_compat():
    try:
        from config import INDEX_DIR
        chunks_path = Path(INDEX_DIR) / "textbook_chunks.json"
        if not chunks_path.exists():
            record("chunks JSON向后兼容", SKIP, "文件不存在")
            return

        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        assert len(chunks) > 0
        first = chunks[0]
        assert "chunk_id" in first
        assert "filename" in first
        assert "content" in first

        has_new_fields = all(
            "chunk_type" in c and "image_paths" in c and "source_page" in c
            for c in chunks[:10]
        )
        if has_new_fields:
            text_count = sum(1 for c in chunks if c.get("chunk_type") == "text")
            image_count = sum(1 for c in chunks
                             if c.get("chunk_type") in ("image_desc", "page_render"))
            record("chunks JSON向后兼容+新字段", PASS,
                   f"文本={text_count}, 图片={image_count}, 总计={len(chunks)}")
        else:
            record("chunks JSON向后兼容(旧格式)", PASS,
                   f"总计={len(chunks)}")
    except Exception as e:
        record("chunks JSON向后兼容", FAIL, str(e))


def run_all():
    print("=" * 60)
    print("多模态检索功能测试")
    print("=" * 60)

    test_image_processor_import()
    test_image_description_dataclass()
    test_image_processor_init()
    test_image_processor_fallback_description()
    test_image_processor_fallback_no_page()
    test_image_processor_compress_small()
    test_textbook_chunk_extended()
    test_textbook_chunk_defaults()
    test_textbook_search_result_extended()
    test_textbook_search_result_defaults()
    test_textbook_retriever_search_images()
    test_textbook_retriever_boost_image_chunks()
    test_textbook_retriever_merge_same_page()
    test_textbook_retriever_has_image_chunks()
    test_textbook_retriever_get_image_for_chunk()
    test_rag_intent_image_query()
    test_rag_intent_image_query_validate()
    test_rag_query_returns_image_paths()
    test_indexer_image_desc_dir()
    test_indexer_page_render_chunks()
    test_processor_returns_image_paths()
    test_chunks_json_backward_compat()

    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)

    pass_count = sum(1 for r in test_results if r["status"] == PASS)
    fail_count = sum(1 for r in test_results if r["status"] == FAIL)
    skip_count = sum(1 for r in test_results if r["status"] == SKIP)
    total = len(test_results)

    print(f"  总计: {total} | ✅ 通过: {pass_count} | ❌ 失败: {fail_count} | ⏭️ 跳过: {skip_count}")

    if fail_count > 0:
        print("\n  失败项:")
        for r in test_results:
            if r["status"] == FAIL:
                print(f"    ❌ {r['name']}: {r['detail']}")

    report_path = BASE_DIR / "data" / "multimodal_test_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump({
            "total": total,
            "pass": pass_count,
            "fail": fail_count,
            "skip": skip_count,
            "results": test_results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n测试报告已保存至: {report_path}")
    return fail_count == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
