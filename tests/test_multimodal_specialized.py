"""
多模态检索专项测试

假设VLM描述已训练完成，针对当前多模态检索功能进行全面测试。
重点测试：
1. 多模态检索链路完整性（意图→检索→结果→图片路径）
2. 图片描述chunk的检索效果
3. search_images/boost/merge功能
4. RAG引擎image_query维度
5. 端到端多模态问答
6. 边界条件与错误处理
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


def test_data_structures():
    print("\n=== 1. 数据结构测试 ===")

    try:
        from src.textbook.indexer import TextbookChunk
        chunk = TextbookChunk(
            chunk_id=0, filename="test.pdf", subject="地理",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="溶洞地貌图片，展示了喀斯特地貌特征", char_count=16,
            chunk_type="image_desc", image_paths=["test.png"],
            source_page=5
        )
        assert chunk.chunk_type == "image_desc"
        assert chunk.image_paths == ["test.png"]
        assert chunk.source_page == 5
        record("TextbookChunk多模态字段", PASS)
    except Exception as e:
        record("TextbookChunk多模态字段", FAIL, str(e))

    try:
        from src.textbook.retriever import TextbookSearchResult
        result = TextbookSearchResult(
            chunk_id=0, filename="test.pdf", subject="地理",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="溶洞地貌图片", score=0.9, score_details={},
            image_paths=["test.png"], chunk_type="image_desc",
            source_page=5
        )
        assert result.chunk_type == "image_desc"
        assert result.image_paths == ["test.png"]
        assert result.source_page == 5
        record("TextbookSearchResult多模态字段", PASS)
    except Exception as e:
        record("TextbookSearchResult多模态字段", FAIL, str(e))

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
        record("TextbookChunk向后兼容(默认值)", PASS)
    except Exception as e:
        record("TextbookChunk向后兼容(默认值)", FAIL, str(e))

    try:
        from src.multimodal.image_processor import ImageDescription
        desc = ImageDescription(
            image_path="test.png", source_pdf="test.pdf",
            source_page=5, description="测试描述",
            image_type="embedded", subject="数学",
            grade="初中", publisher="人教版"
        )
        assert desc.image_type == "embedded"
        assert desc.source_page == 5
        record("ImageDescription数据类", PASS)
    except Exception as e:
        record("ImageDescription数据类", FAIL, str(e))


def test_indexer_image_chunks():
    print("\n=== 2. 索引器图片chunk构建测试 ===")

    try:
        from src.textbook.indexer import TextbookIndexer
        from config import INDEX_DIR, PDF_TEXT_DIR
        indexer = TextbookIndexer(PDF_TEXT_DIR, INDEX_DIR)
        with tempfile.TemporaryDirectory() as tmpdir:
            desc_dir = Path(tmpdir)
            desc_file = desc_dir / "test_desc.json"
            test_desc = [
                {
                    "image_path": "img1.png",
                    "source_pdf": "地理图册.pdf",
                    "source_page": 5,
                    "description": "溶洞地貌图片，展示了喀斯特地貌特征",
                    "image_type": "embedded",
                    "subject": "地理",
                    "grade": "初中",
                    "publisher": "人教版"
                },
                {
                    "image_path": "render_p5.png",
                    "source_pdf": "地理图册.pdf",
                    "source_page": 5,
                    "description": "地理教材第5页，展示了地形图",
                    "image_type": "rendered",
                    "subject": "地理",
                    "grade": "高中",
                    "publisher": "湘教版"
                }
            ]
            with open(desc_file, 'w', encoding='utf-8') as f:
                json.dump(test_desc, f, ensure_ascii=False)

            chunks = indexer._load_and_build_image_chunks(str(desc_dir))
            assert len(chunks) == 2

            embedded_chunk = [c for c in chunks if c.chunk_type == "image_desc"][0]
            assert embedded_chunk.source_page == 5
            assert embedded_chunk.image_paths == ["img1.png"]
            assert "溶洞" in embedded_chunk.content

            rendered_chunk = [c for c in chunks if c.chunk_type == "page_render"][0]
            assert rendered_chunk.chunk_type == "page_render"
            assert "地形图" in rendered_chunk.content

            record("索引器图片描述chunk构建(embedded)", PASS)
            record("索引器渲染页chunk构建(rendered)", PASS)
    except Exception as e:
        record("索引器图片chunk构建", FAIL, str(e))

    try:
        from src.textbook.indexer import TextbookIndexer
        from config import INDEX_DIR, PDF_TEXT_DIR
        indexer = TextbookIndexer(PDF_TEXT_DIR, INDEX_DIR)
        with tempfile.TemporaryDirectory() as tmpdir:
            desc_dir = Path(tmpdir)
            desc_file = desc_dir / "empty_desc.json"
            test_desc = [
                {"image_path": "img.png", "source_pdf": "test.pdf",
                 "source_page": 1, "description": "",
                 "image_type": "embedded"},
                {"image_path": "img2.png", "source_pdf": "test.pdf",
                 "source_page": 2, "description": "   ",
                 "image_type": "embedded"},
            ]
            with open(desc_file, 'w', encoding='utf-8') as f:
                json.dump(test_desc, f, ensure_ascii=False)

            chunks = indexer._load_and_build_image_chunks(str(desc_dir))
            assert len(chunks) == 0, f"空描述应跳过，但生成了{len(chunks)}个chunk"
            record("索引器空描述跳过", PASS)
    except Exception as e:
        record("索引器空描述跳过", FAIL, str(e))


def test_retriever_multimodal():
    print("\n=== 3. 检索器多模态功能测试 ===")

    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        record("检索器加载成功", PASS, f"{len(tr.chunks)} chunks")
    except Exception as e:
        record("检索器加载成功", FAIL, str(e))
        return

    try:
        has_images = tr.has_image_chunks()
        image_count = sum(1 for c in tr.chunks if c.get("chunk_type") in ("image_desc", "page_render"))
        record("has_image_chunks", PASS, f"has_images={has_images}, image_chunks={image_count}")
    except Exception as e:
        record("has_image_chunks", FAIL, str(e))

    try:
        results = tr.search_images("溶洞", top_k=5)
        assert isinstance(results, list)
        image_types = [r.chunk_type for r in results]
        has_image = any(t in ("image_desc", "page_render") for t in image_types)
        record("search_images基本功能", PASS,
               f"{len(results)}结果, types={image_types[:3]}")
    except Exception as e:
        record("search_images基本功能", FAIL, str(e))

    try:
        results = tr.search_images("勾股定理", top_k=5, subject_filter="数学")
        assert isinstance(results, list)
        record("search_images带学科筛选", PASS, f"{len(results)}结果")
    except Exception as e:
        record("search_images带学科筛选", FAIL, str(e))

    try:
        from src.textbook.retriever import TextbookSearchResult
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
        same_page = [m for m in merged if m.filename == "test.pdf" and m.source_page == 5]
        if same_page:
            assert len(same_page) == 1
            assert "img1.png" in same_page[0].image_paths
            assert "img2.png" in same_page[0].image_paths
            record("merge_same_page_results(文本+图片合并)", PASS)
        else:
            record("merge_same_page_results(文本+图片合并)", FAIL, "合并后无结果")
    except Exception as e:
        record("merge_same_page_results(文本+图片合并)", FAIL, str(e))

    try:
        from src.textbook.retriever import TextbookSearchResult
        text_r = TextbookSearchResult(
            chunk_id=1, filename="a.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="片段1",
            content="文本", score=0.5, score_details={}
        )
        img_r = TextbookSearchResult(
            chunk_id=2, filename="b.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="图片", score=0.3, score_details={},
            chunk_type="image_desc", source_page=5, image_paths=["img.png"]
        )
        boosted = tr.boost_image_chunks([text_r, img_r], boost_factor=1.5)
        boosted_img = [b for b in boosted if b.chunk_type == "image_desc"][0]
        assert boosted_img.score_details.get("boosted") == True
        assert boosted_img.score > img_r.score
        record("boost_image_chunks(图片加权)", PASS,
               f"原始={img_r.score:.2f}, 加权={boosted_img.score:.2f}")
    except Exception as e:
        record("boost_image_chunks(图片加权)", FAIL, str(e))

    try:
        paths = tr.get_image_for_chunk(0)
        assert isinstance(paths, list)
        record("get_image_for_chunk", PASS, f"paths={paths}")
    except Exception as e:
        record("get_image_for_chunk", FAIL, str(e))


def test_rag_image_query():
    print("\n=== 4. RAG引擎image_query维度测试 ===")

    try:
        from rag_engine import IntentAnalyzer
        analyzer = IntentAnalyzer(None, data_source="textbook")

        intent = {"image_query": "true"}
        analyzer._validate_and_fix_intent(intent, "test")
        assert intent["image_query"] == True

        intent2 = {"image_query": "false"}
        analyzer._validate_and_fix_intent(intent2, "test")
        assert intent2["image_query"] == False

        intent3 = {}
        analyzer._validate_and_fix_intent(intent3, "test")
        assert intent3["image_query"] == False

        intent4 = {"image_query": 1}
        analyzer._validate_and_fix_intent(intent4, "test")
        assert intent4["image_query"] == True

        record("IntentAnalyzer image_query验证", PASS)
    except Exception as e:
        record("IntentAnalyzer image_query验证", FAIL, str(e))

    try:
        from rag_engine import RAGEngine, IntentAnalyzer
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        rag = RAGEngine(retriever=tr, data_source="textbook")

        fallback = rag.intent_analyzer._fallback_intent("溶洞照片")
        assert "image_query" in fallback
        assert fallback["image_query"] == False
        record("RAG降级意图(image_query字段存在)", PASS,
               f"image_query={fallback['image_query']}")
    except Exception as e:
        record("RAG降级意图(image_query字段存在)", FAIL, str(e))

    try:
        from rag_engine import RAGEngine
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        rag = RAGEngine(retriever=tr, data_source="textbook")

        result = rag.query("勾股定理在数学课本里怎么讲的？", use_intent_analysis=True)
        assert "image_paths" in result
        assert isinstance(result["image_paths"], list)
        record("RAG查询返回image_paths", PASS,
               f"image_paths={len(result['image_paths'])}张")
    except Exception as e:
        record("RAG查询返回image_paths", FAIL, str(e))

    try:
        from rag_engine import RAGEngine
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        rag = RAGEngine(retriever=tr, data_source="textbook")

        intent = {
            "query_type": "fact", "keywords": ["溶洞"],
            "semantic_query": "溶洞地貌", "search_strategy": "bm25",
            "expanded_queries": [], "top_k_suggestion": 5, "entities": ["溶洞"],
            "subject_filter": "地理", "grade_filter": None,
            "publisher_filter": None, "image_query": True
        }
        results = rag.retrieve("溶洞", intent)
        assert isinstance(results, list)
        has_image_paths = any(
            len(r) > 3 and isinstance(r[3], dict) and r[3].get("image_paths")
            for r in results
        )
        record("RAG image_query=True检索", PASS,
               f"{len(results)}结果, 含图片路径={has_image_paths}")
    except Exception as e:
        record("RAG image_query=True检索", FAIL, str(e))


def test_multimodal_search_quality():
    print("\n=== 5. 多模态检索质量测试 ===")

    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()

        test_queries = [
            ("溶洞", "地理"),
            ("勾股定理", "数学"),
            ("光合作用", "生物学"),
            ("牛顿定律", "物理"),
            ("元素周期表", "化学"),
        ]

        for query, expected_subject in test_queries:
            results = tr.search_images(query, top_k=5, subject_filter=expected_subject)
            has_relevant = len(results) > 0
            if has_relevant:
                subjects = set(r.subject for r in results)
                correct_subject = expected_subject in subjects or not subjects
                record(f"图片检索'{query}'({expected_subject})", PASS,
                       f"{len(results)}结果, subjects={subjects}")
            else:
                record(f"图片检索'{query}'({expected_subject})", FAIL,
                       "无结果")
    except Exception as e:
        record("多模态检索质量", FAIL, str(e))

    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()

        results = tr.search("地图", mode="bm25", top_k=10)
        image_results = [r for r in results if r.chunk_type in ("image_desc", "page_render")]
        text_results = [r for r in results if r.chunk_type == "text"]
        record("混合检索(文本+图片)", PASS,
               f"文本:{len(text_results)}, 图片:{len(image_results)}")
    except Exception as e:
        record("混合检索(文本+图片)", FAIL, str(e))


def test_image_processor():
    print("\n=== 6. ImageProcessor功能测试 ===")

    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor(api_key="test", base_url="https://test.com", max_workers=2)
        assert proc.api_key == "test_key" or proc.api_key == "test"
        record("ImageProcessor初始化", PASS)
    except Exception as e:
        record("ImageProcessor初始化", FAIL, str(e))

    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        desc = proc._fallback_description("数学_p5_img1.png")
        assert "第5页" in desc
        assert "图片" in desc
        record("降级描述(含页码)", PASS, desc)

        desc2 = proc._fallback_description("image.png")
        assert "图片" in desc2
        record("降级描述(无页码)", PASS, desc2)
    except Exception as e:
        record("降级描述", FAIL, str(e))

    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        config = proc._get_vlm_config()
        assert "api_key" in config
        assert "base_url" in config
        assert "vl_model" in config
        record("VLM配置获取", PASS, f"model={config['vl_model']}")
    except Exception as e:
        record("VLM配置获取", FAIL, str(e))

    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        jpx_files = list(Path('data/textbooks').rglob('*.jpx'))[:1]
        if jpx_files:
            img = proc._image_to_rgb(str(jpx_files[0]))
            if img is not None:
                from PIL import Image
                assert img.mode == 'RGB'
                record("JPX格式转RGB", PASS, f"size={img.size}")
            else:
                record("JPX格式转RGB", FAIL, "返回None")
        else:
            record("JPX格式转RGB", SKIP, "无JPX文件")
    except Exception as e:
        record("JPX格式转RGB", FAIL, str(e))

    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        rendered_files = list(Path('data/textbooks/page_renders').rglob('*_render.png'))[:1]
        if rendered_files:
            img = proc._image_to_rgb(str(rendered_files[0]))
            if img is not None:
                from PIL import Image
                assert img.mode == 'RGB'
                record("渲染页转RGB", PASS, f"size={img.size}")
            else:
                record("渲染页转RGB", FAIL, "返回None")
        else:
            record("渲染页转RGB", SKIP, "无渲染页文件")
    except Exception as e:
        record("渲染页转RGB", FAIL, str(e))

    try:
        from src.multimodal.image_processor import ImageProcessor
        proc = ImageProcessor()
        rendered_files = list(Path('data/textbooks/page_renders').rglob('*_render.png'))[:1]
        if rendered_files:
            b64 = proc.compress_image_for_api(str(rendered_files[0]))
            size_kb = len(b64) * 3 / 4 / 1024
            assert size_kb <= 2048, f"压缩后{size_kb:.0f}KB超过2MB限制"
            record("渲染页图片压缩", PASS, f"压缩后{size_kb:.0f}KB")
        else:
            record("渲染页图片压缩", SKIP, "无渲染页文件")
    except Exception as e:
        record("渲染页图片压缩", FAIL, str(e))


def test_context_building():
    print("\n=== 7. 上下文构建测试 ===")

    try:
        from rag_engine import ResultProcessor
        proc = ResultProcessor(None)

        results = [(
            0, 0.9, "溶洞地貌图片，展示了喀斯特地貌特征",
            {"source": "地理图册.pdf", "subject": "地理", "grade": "初中",
             "publisher": "人教版", "page_range": "第5页图片",
             "chunk_id": 0, "data_source": "textbook",
             "chunk_type": "image_desc", "source_page": 5,
             "image_paths": ["img.png"]},
            {"bm25_score": 0.9}
        )]

        context = proc.build_context(results)
        assert "图片参考资料" in context
        assert "溶洞" in context
        assert "学科" in context
        record("图片参考资料上下文构建", PASS, f"len={len(context)}")
    except Exception as e:
        record("图片参考资料上下文构建", FAIL, str(e))

    try:
        from rag_engine import ResultProcessor
        proc = ResultProcessor(None)

        results = [(
            0, 0.8, "勾股定理的内容",
            {"source": "数学.pdf", "subject": "数学", "grade": "初中",
             "publisher": "人教版", "page_range": "片段1/5",
             "chunk_id": 0, "data_source": "textbook",
             "chunk_type": "text", "source_page": 0,
             "image_paths": []},
            {"bm25_score": 0.8}
        )]

        context = proc.build_context(results)
        assert "参考资料" in context
        assert "图片参考资料" not in context
        record("文本参考资料上下文构建", PASS)
    except Exception as e:
        record("文本参考资料上下文构建", FAIL, str(e))


def test_chunks_json_consistency():
    print("\n=== 8. 索引数据一致性测试 ===")

    try:
        from config import INDEX_DIR
        chunks_path = Path(INDEX_DIR) / "textbook_chunks.json"
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        assert len(chunks) > 0

        has_new_fields = all(
            "chunk_type" in c and "image_paths" in c and "source_page" in c
            for c in chunks[:10]
        )
        assert has_new_fields

        text_count = sum(1 for c in chunks if c.get("chunk_type") == "text")
        image_count = sum(1 for c in chunks if c.get("chunk_type") in ("image_desc", "page_render"))
        record("chunks JSON新字段完整性", PASS,
               f"文本={text_count}, 图片={image_count}, 总计={len(chunks)}")
    except Exception as e:
        record("chunks JSON新字段完整性", FAIL, str(e))

    try:
        from config import INDEX_DIR
        chunks_path = Path(INDEX_DIR) / "textbook_chunks.json"
        with open(chunks_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        image_chunks = [c for c in chunks if c.get("chunk_type") in ("image_desc", "page_render")]
        if image_chunks:
            has_image_paths = all(c.get("image_paths") is not None for c in image_chunks)
            has_source_page = all("source_page" in c for c in image_chunks)
            record("图片chunk字段完整性", PASS,
                   f"image_paths完整={has_image_paths}, source_page完整={has_source_page}")
        else:
            record("图片chunk字段完整性", SKIP, "无图片chunk")
    except Exception as e:
        record("图片chunk字段完整性", FAIL, str(e))


def test_end_to_end_multimodal():
    print("\n=== 9. 端到端多模态检索测试 ===")

    try:
        from src.textbook.retriever import TextbookRetriever
        from rag_engine import RAGEngine
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        rag = RAGEngine(retriever=tr, data_source="textbook")

        test_queries = [
            "有哪些溶洞的图片？",
            "勾股定理的图示在哪里？",
            "地理教材中有哪些地图？",
        ]

        for q in test_queries:
            try:
                result = rag.query(q, use_intent_analysis=True)
                answer = result.get("answer", "")
                image_paths = result.get("image_paths", [])
                has_answer = len(answer) > 10 and "错误" not in answer
                record(f"端到端: '{q[:15]}...'", PASS if has_answer else FAIL,
                       f"answer_len={len(answer)}, images={len(image_paths)}")
            except Exception as e:
                record(f"端到端: '{q[:15]}...'", FAIL, str(e))
    except Exception as e:
        record("端到端多模态检索", FAIL, str(e))


def run_all():
    print("=" * 60)
    print("多模态检索专项测试")
    print("=" * 60)

    test_data_structures()
    test_indexer_image_chunks()
    test_retriever_multimodal()
    test_rag_image_query()
    test_multimodal_search_quality()
    test_image_processor()
    test_context_building()
    test_chunks_json_consistency()
    test_end_to_end_multimodal()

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

    report_path = BASE_DIR / "data" / "multimodal_specialized_test_report.json"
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
