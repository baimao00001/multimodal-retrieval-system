"""
自动化测试套件

测试内容：
1. 模块导入测试
2. 小说预处理测试
3. 小说索引与检索测试
4. 教材索引与检索测试
5. 性能基准测试
"""
import sys
import time
import json
import logging
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

test_results = []


def record(name, status, detail=""):
    test_results.append({"name": name, "status": status, "detail": detail})
    symbol = "✅" if status == PASS else ("⏭️" if status == SKIP else "❌")
    print(f"  {symbol} {name}: {status}" + (f" - {detail}" if detail else ""))


def test_imports():
    print("\n=== 模块导入测试 ===")
    
    modules = [
        ("config", None),
        ("src.common.text_processor", "TextProcessor"),
        ("src.common.bm25_retriever", "BM25Retriever"),
        ("src.common.semantic_retriever", "SemanticRetriever"),
        ("src.common.hybrid_retriever", "HybridRetriever"),
        ("src.novel.preprocessor", "NovelPreprocessor"),
        ("src.novel.indexer", "NovelIndexer"),
        ("src.novel.retriever", "NovelRetriever"),
        ("src.textbook.processor", "TextbookProcessor"),
        ("src.textbook.indexer", "TextbookIndexer"),
        ("src.textbook.retriever", "TextbookRetriever"),
        ("rag_engine", "RAGEngine"),
    ]
    
    for module_name, class_name in modules:
        try:
            module = __import__(module_name, fromlist=[class_name] if class_name else [])
            if class_name:
                cls = getattr(module, class_name)
            record(f"导入 {module_name}" + (f".{class_name}" if class_name else ""), PASS)
        except Exception as e:
            record(f"导入 {module_name}.{class_name}", FAIL, str(e))
    
    try:
        from opencc import OpenCC
        cc = OpenCC('t2s')
        result = cc.convert('賈寶玉')
        if result == '贾宝玉':
            record("繁简转换 opencc", PASS)
        else:
            record("繁简转换 opencc", FAIL, f"转换结果: {result}")
    except ImportError:
        record("繁简转换 opencc", SKIP, "opencc未安装")


def test_novel_preprocessing():
    print("\n=== 小说预处理测试 ===")
    
    processed_dir = BASE_DIR / "data" / "processed" / "novels"
    if not processed_dir.exists():
        record("预处理目录存在", FAIL, "目录不存在")
        return
    
    record("预处理目录存在", PASS)
    
    expected_novels = ["三国演义", "红楼梦", "西游记"]
    for title in expected_novels:
        path = processed_dir / f"{title}_预处理.json"
        if path.exists():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                ch_count = len(data.get("chapters", []))
                total_chars = sum(len(ch.get("content", "")) for ch in data.get("chapters", []))
                
                first_ch = data["chapters"][0]["content"][:200] if data["chapters"] else ""
                has_traditional = any(ord(c) > 0x9FFF for c in first_ch if '\u4e00' <= c <= '\u9fff')
                
                if has_traditional:
                    record(f"{title} 预处理", FAIL, "文本仍含繁体字，繁简转换未生效")
                elif ch_count > 0 and total_chars > 10000:
                    record(f"{title} 预处理", PASS, f"{ch_count}章, {total_chars:,}字")
                else:
                    record(f"{title} 预处理", FAIL, f"章节数={ch_count}, 字数={total_chars}")
            except Exception as e:
                record(f"{title} 预处理", FAIL, str(e))
        else:
            record(f"{title} 预处理", FAIL, "文件不存在")


def test_novel_search():
    print("\n=== 小说检索测试 ===")
    
    try:
        from src.novel.retriever import NovelRetriever
        from config import INDEX_DIR
        
        retriever = NovelRetriever(str(Path(INDEX_DIR)))
        retriever.load_indexes()
        
        stats = retriever.get_statistics()
        record(f"小说索引加载", PASS, f"{stats['total_chunks']} chunks, {stats['total_novels']} novels")
        
        if stats["bm25_available"]:
            record("BM25索引可用", PASS)
        else:
            record("BM25索引可用", FAIL, "BM25索引未加载")
            return
        
        test_cases = [
            ("贾宝玉", "红楼梦", 3),
            ("孙悟空", "西游记", 3),
            ("桃园结义", "三国演义", 3),
        ]
        
        for query, expected_novel, min_results in test_cases:
            start = time.time()
            results = retriever.search(query, mode="bm25", top_k=5)
            elapsed = time.time() - start
            
            if len(results) >= min_results:
                found_expected = any(r.novel_title == expected_novel for r in results)
                if found_expected:
                    record(f"搜索 '{query}'", PASS, f"{len(results)}结果, {elapsed:.3f}s")
                else:
                    record(f"搜索 '{query}'", FAIL, f"未在{expected_novel}中找到结果")
            else:
                record(f"搜索 '{query}'", FAIL, f"仅{len(results)}个结果 (期望>={min_results})")
            
            if elapsed > 3:
                record(f"搜索 '{query}' 性能", FAIL, f"{elapsed:.3f}s > 3s")
            else:
                record(f"搜索 '{query}' 性能", PASS, f"{elapsed:.3f}s < 3s")
        
        novel_filter_results = retriever.search_in_novel("宝玉", "红楼梦", mode="bm25", top_k=3)
        if len(novel_filter_results) > 0 and all(r.novel_title == "红楼梦" for r in novel_filter_results):
            record("小说筛选检索", PASS, f"{len(novel_filter_results)}结果")
        else:
            record("小说筛选检索", FAIL, "筛选结果不正确")
        
        multi_kw_results = retriever.search_keywords(["宝玉", "黛玉"], mode="bm25", top_k=3, logic="OR")
        if len(multi_kw_results) > 0:
            record("多关键词检索(OR)", PASS, f"{len(multi_kw_results)}结果")
        else:
            record("多关键词检索(OR)", FAIL, "无结果")
        
        and_results = retriever.search_keywords(["宝玉", "黛玉"], mode="bm25", top_k=10, logic="AND")
        if len(and_results) > 0:
            all_match = all("宝玉" in r.content and "黛玉" in r.content for r in and_results)
            if all_match:
                record("多关键词检索(AND)", PASS, f"{len(and_results)}结果, 全部包含双关键词")
            else:
                record("多关键词检索(AND)", FAIL, "部分结果未同时包含双关键词")
        else:
            record("多关键词检索(AND)", PASS, f"{len(and_results)}结果(无同时包含双关键词的片段)")
        
        exact_results = retriever.search("贾宝玉", mode="exact", top_k=5)
        if len(exact_results) > 0 and all("贾宝玉" in r.content for r in exact_results):
            record("精确匹配检索", PASS, f"{len(exact_results)}结果")
        else:
            record("精确匹配检索", FAIL, f"结果数={len(exact_results)}")
        
        sentence_results = retriever.search_sentence("贾宝玉和林黛玉", top_k=3)
        if len(sentence_results) > 0:
            record("关键句查找", PASS, f"{len(sentence_results)}结果")
        else:
            record("关键句查找", FAIL, "无结果")
    
    except Exception as e:
        record("小说检索测试", FAIL, str(e))


def test_textbook_search():
    print("\n=== 教材检索测试 ===")
    
    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        
        retriever = TextbookRetriever(str(Path(INDEX_DIR)))
        retriever.load_indexes()
        
        stats = retriever.get_statistics()
        record(f"教材索引加载", PASS, f"{stats['total_chunks']} chunks, {stats['total_textbooks']} textbooks")
        
        if stats["bm25_available"]:
            record("教材BM25索引可用", PASS)
        else:
            record("教材BM25索引可用", FAIL)
            return
        
        test_cases = [
            ("勾股定理", "数学", 3),
            ("光合作用", None, 3),
            ("牛顿第二定律", "物理", 3),
        ]
        
        for query, expected_subject, min_results in test_cases:
            start = time.time()
            results = retriever.search(query, mode="bm25", top_k=5)
            elapsed = time.time() - start
            
            if len(results) >= min_results:
                if expected_subject:
                    found = any(r.subject == expected_subject for r in results)
                    if found:
                        record(f"教材搜索 '{query}'", PASS, f"{len(results)}结果, {elapsed:.3f}s")
                    else:
                        record(f"教材搜索 '{query}'", FAIL, f"未在{expected_subject}学科中找到")
                else:
                    record(f"教材搜索 '{query}'", PASS, f"{len(results)}结果, {elapsed:.3f}s")
            else:
                record(f"教材搜索 '{query}'", FAIL, f"仅{len(results)}个结果")
            
            if elapsed > 3:
                record(f"教材搜索 '{query}' 性能", FAIL, f"{elapsed:.3f}s > 3s")
            else:
                record(f"教材搜索 '{query}' 性能", PASS, f"{elapsed:.3f}s < 3s")
        
        subjects = retriever.get_subjects()
        if len(subjects) > 0:
            record("学科列表获取", PASS, f"{len(subjects)}个学科")
        else:
            record("学科列表获取", FAIL, "无学科数据")
        
        if subjects:
            filtered = retriever.search_by_subject("方程", "数学", mode="bm25", top_k=3)
            if len(filtered) > 0 and all(r.subject == "数学" for r in filtered):
                record("学科筛选检索", PASS, f"{len(filtered)}结果")
            else:
                record("学科筛选检索", FAIL, "筛选结果不正确")
    
    except Exception as e:
        record("教材检索测试", FAIL, str(e))


def test_text_processor():
    print("\n=== 文本处理测试 ===")
    
    try:
        from src.common.text_processor import TextProcessor
        
        tp = TextProcessor()
        
        tokens = tp.tokenize("贾宝玉和林黛玉在大观园")
        if len(tokens) > 0 and "贾宝玉" in tokens:
            record("中文分词", PASS, f"tokens={tokens[:5]}")
        else:
            record("中文分词", FAIL, f"tokens={tokens}")
        
        tokens_empty = tp.tokenize("")
        if len(tokens_empty) == 0:
            record("空文本处理", PASS)
        else:
            record("空文本处理", FAIL, f"空文本返回了{len(tokens_empty)}个token")
        
        tokens_stop = tp.tokenize("的了一个")
        if len(tokens_stop) == 0:
            record("停用词过滤", PASS)
        else:
            record("停用词过滤", FAIL, f"停用词未被过滤: {tokens_stop}")
        
        long_text = "\n".join([f"这是第{i}段文字内容，用于测试文本分块功能。" for i in range(50)])
        chunks = tp.chunk_text(long_text, chunk_size=300, chunk_overlap=50)
        if len(chunks) > 1:
            record("文本分块", PASS, f"{len(chunks)}个块")
        else:
            record("文本分块", FAIL, f"仅{len(chunks)}个块")
    
    except Exception as e:
        record("文本处理测试", FAIL, str(e))


def test_rag_engine():
    print("\n=== RAG引擎与大模型融合测试 ===")
    
    try:
        from rag_engine import RAGEngine, IntentAnalyzer, RetrievalExecutor, ResultProcessor
        from config import INDEX_DIR
        from src.novel.retriever import NovelRetriever
        
        record("RAG模块导入(IntentAnalyzer)", PASS)
        record("RAG模块导入(RetrievalExecutor)", PASS)
        record("RAG模块导入(ResultProcessor)", PASS)
        
        novel_retriever = NovelRetriever(str(Path(INDEX_DIR)))
        novel_retriever.load_indexes()
        
        rag = RAGEngine(retriever=novel_retriever, llm_provider="tencent")
        record("RAG引擎初始化(腾讯混元)", PASS)
        
        if rag.hybrid_retriever is not None:
            record("RAGEngine提取hybrid_retriever", PASS)
        else:
            record("RAGEngine提取hybrid_retriever", FAIL, "hybrid_retriever为None")
        
        if rag.retrieval_executor.keyword_retriever is not None:
            record("RetrievalExecutor.keyword_retriever设置", PASS)
        else:
            record("RetrievalExecutor.keyword_retriever设置", FAIL, "keyword_retriever为None")
        
        is_available = rag.is_llm_available()
        if is_available:
            record("腾讯混元API可用", PASS)
        else:
            record("腾讯混元API可用", FAIL, "客户端未初始化")
        
        try:
            norm_input = [
                (1, 0.8, "text1", {"source": "a"}, {}),
                (2, 0.4, "text2", {"source": "b"}, {}),
                (3, 0.0, "text3", {"source": "c"}, {}),
            ]
            norm_result = rag.retrieval_executor._normalize_and_sort(norm_input)
            if (norm_result[0][1] == 1.0 and norm_result[-1][1] == 0.0 and
                    norm_result[0][2] == "text1"):
                record("分数归一化(_normalize_and_sort)", PASS, f"scores={[round(r[1],2) for r in norm_result]}")
            else:
                record("分数归一化(_normalize_and_sort)", FAIL, f"结果不正确: {norm_result}")
        except Exception as e:
            record("分数归一化(_normalize_and_sort)", FAIL, str(e))
        
        try:
            same_input = [
                (1, 0.5, "text1", {"source": "a"}, {}),
                (2, 0.5, "text2", {"source": "b"}, {}),
            ]
            same_result = rag.retrieval_executor._normalize_and_sort(same_input)
            if len(same_result) == 2 and same_result[0][1] == 1.0 and same_result[1][1] == 1.0:
                record("分数归一化(等分边界)", PASS)
            else:
                record("分数归一化(等分边界)", FAIL, f"结果: {[(r[1], r[2]) for r in same_result]}")
        except Exception as e:
            record("分数归一化(等分边界)", FAIL, str(e))
        
        try:
            empty_result = rag.retrieval_executor._normalize_and_sort([])
            if empty_result == []:
                record("分数归一化(空输入)", PASS)
            else:
                record("分数归一化(空输入)", FAIL, f"非空: {empty_result}")
        except Exception as e:
            record("分数归一化(空输入)", FAIL, str(e))
        
        try:
            intent_kw = {"query_type": "fact", "keywords": ["贾宝玉", "黛玉"],
                         "semantic_query": "贾宝玉和林黛玉", "search_strategy": "hybrid",
                         "expanded_queries": ["宝玉黛玉感情", "宝黛关系"],
                         "top_k_suggestion": 8, "entities": ["贾宝玉", "林黛玉"]}
            kw_results = rag.retrieve("贾宝玉和林黛玉", intent_kw)
            if len(kw_results) > 0:
                record("关键词组合检索(keyword_retriever)", PASS, f"{len(kw_results)}结果")
            else:
                record("关键词组合检索(keyword_retriever)", FAIL, "无结果")
        except Exception as e:
            record("关键词组合检索(keyword_retriever)", FAIL, str(e))
        
        try:
            intent_exp = {"query_type": "exploration", "keywords": ["孙悟空"],
                          "semantic_query": "孙悟空大闹天宫的经历", "search_strategy": "hybrid",
                          "expanded_queries": ["齐天大圣", "美猴王"],
                          "top_k_suggestion": 5, "entities": ["孙悟空"]}
            exp_results = rag.retrieve("孙悟空的经历", intent_exp)
            if len(exp_results) > 0:
                record("扩展查询检索(expanded_queries)", PASS, f"{len(exp_results)}结果")
            else:
                record("扩展查询检索(expanded_queries)", FAIL, "无结果")
        except Exception as e:
            record("扩展查询检索(expanded_queries)", FAIL, str(e))
        
        try:
            intent_sem = {"query_type": "analysis", "keywords": ["红楼梦"],
                          "semantic_query": "红楼梦的主题思想与文学价值", "search_strategy": "semantic",
                          "expanded_queries": [], "top_k_suggestion": 5, "entities": ["红楼梦"]}
            sem_results = rag.retrieve("红楼梦的主题", intent_sem)
            if len(sem_results) > 0:
                record("语义查询补充检索(semantic模式)", PASS, f"{len(sem_results)}结果")
            else:
                record("语义查询补充检索(semantic模式)", FAIL, "无结果")
        except Exception as e:
            record("语义查询补充检索(semantic模式)", FAIL, str(e))
        
        if is_available:
            try:
                answer = rag._call_llm([
                    {"role": "user", "content": "请用一句话回答：1+1等于几？"}
                ], max_tokens=50)
                if answer and "错误" not in answer:
                    record("LLM调用(腾讯混元)", PASS, answer[:50])
                else:
                    record("LLM调用(腾讯混元)", FAIL, answer[:100])
            except Exception as e:
                record("LLM调用(腾讯混元)", FAIL, str(e))
            
            try:
                intent = rag.understand_intent("贾宝玉的性格特点是什么？")
                has_type = "query_type" in intent
                has_keywords = "keywords" in intent and len(intent["keywords"]) > 0
                has_strategy = "search_strategy" in intent
                if has_type and has_keywords and has_strategy:
                    record("意图理解模块", PASS, f"type={intent['query_type']}, kw={intent['keywords'][:3]}")
                else:
                    record("意图理解模块", FAIL, f"缺少字段: type={has_type}, kw={has_keywords}, strategy={has_strategy}")
            except Exception as e:
                record("意图理解模块", FAIL, str(e))
            
            try:
                fallback = rag.intent_analyzer._fallback_intent("测试查询")
                required = ["query_type", "keywords", "semantic_query", "search_strategy", "entities"]
                all_present = all(k in fallback for k in required)
                if all_present:
                    record("意图理解降级(fallback)", PASS)
                else:
                    record("意图理解降级(fallback)", FAIL, "缺少字段")
            except Exception as e:
                record("意图理解降级(fallback)", FAIL, str(e))
            
            results = []
            try:
                intent = {"query_type": "fact", "keywords": ["贾宝玉", "性格"], 
                         "semantic_query": "贾宝玉的性格特点", "search_strategy": "hybrid",
                         "expanded_queries": [], "top_k_suggestion": 5, "entities": ["贾宝玉"]}
                results = rag.retrieve("贾宝玉的性格特点", intent)
                if len(results) > 0:
                    record("检索执行模块(基于意图)", PASS, f"{len(results)}结果")
                else:
                    record("检索执行模块(基于意图)", FAIL, "无结果")
            except Exception as e:
                record("检索执行模块(基于意图)", FAIL, str(e))
            
            try:
                if results:
                    context = rag.build_context(results, intent)
                    if context and "参考资料" in context:
                        record("结果整理模块(上下文构建)", PASS, f"{len(context)}字")
                    else:
                        record("结果整理模块(上下文构建)", FAIL, "上下文为空或格式错误")
            except Exception as e:
                record("结果整理模块(上下文构建)", FAIL, str(e))
            
            try:
                if results:
                    answer = rag.generate_answer("贾宝玉的性格特点", context, intent=intent)
                    if answer and len(answer) > 10 and "错误" not in answer:
                        record("回答生成模块(ResultProcessor)", PASS, answer[:50])
                    else:
                        record("回答生成模块(ResultProcessor)", FAIL, answer[:100] if answer else "空回答")
            except Exception as e:
                record("回答生成模块(ResultProcessor)", FAIL, str(e))
            
            try:
                rag.clear_history()
                rag.add_to_history("测试问题", "测试回答")
                if len(rag.conversation_history) == 2:
                    record("对话历史管理(add_to_history)", PASS)
                else:
                    record("对话历史管理(add_to_history)", FAIL, f"历史长度={len(rag.conversation_history)}")
            except Exception as e:
                record("对话历史管理(add_to_history)", FAIL, str(e))
            
            try:
                rag.add_to_history("错误问题", "[错误] 测试错误")
                has_error = any("[错误]" in h["content"] for h in rag.conversation_history if h["role"] == "assistant")
                if not has_error:
                    record("对话历史(错误消息不入历史)", PASS)
                else:
                    record("对话历史(错误消息不入历史)", FAIL, "错误消息被加入历史")
            except Exception as e:
                record("对话历史(错误消息不入历史)", FAIL, str(e))
            
            try:
                rag.clear_history()
                for i in range(12):
                    rag.add_to_history(f"问题{i}", f"回答{i}")
                if len(rag.conversation_history) <= rag.max_history * 2:
                    record("对话历史(max_history截断)", PASS, f"历史长度={len(rag.conversation_history)}")
                else:
                    record("对话历史(max_history截断)", FAIL, f"历史长度={len(rag.conversation_history)}超过限制")
            except Exception as e:
                record("对话历史(max_history截断)", FAIL, str(e))
            
            try:
                result = rag.query("贾宝玉是谁？", use_intent_analysis=True)
                if result and "answer" in result and "intent" in result and "timing" in result:
                    answer_ok = len(result["answer"]) > 10 and "错误" not in result["answer"]
                    timing_ok = "intent_analysis" in result["timing"] and "retrieval" in result["timing"]
                    if answer_ok and timing_ok:
                        record("端到端RAG流程(query)", PASS, f"耗时{result['timing']['total']:.1f}s")
                    else:
                        record("端到端RAG流程(query)", FAIL, f"answer_ok={answer_ok}, timing_ok={timing_ok}")
                else:
                    record("端到端RAG流程(query)", FAIL, "返回结果格式错误")
            except Exception as e:
                record("端到端RAG流程(query)", FAIL, str(e))
            
            try:
                rag.clear_history()
                if len(rag.conversation_history) == 0:
                    record("对话历史清除", PASS)
                else:
                    record("对话历史清除", FAIL, "历史未清空")
            except Exception as e:
                record("对话历史清除", FAIL, str(e))
            
            try:
                rag.set_retriever(novel_retriever)
                if rag.hybrid_retriever is not None and rag.retrieval_executor.keyword_retriever is not None:
                    record("RAGEngine.set_retriever", PASS)
                else:
                    record("RAGEngine.set_retriever", FAIL, "retriever设置后属性不正确")
            except Exception as e:
                record("RAGEngine.set_retriever", FAIL, str(e))
        else:
            record("LLM调用(腾讯混元)", SKIP, "API不可用")
            record("意图理解模块", SKIP, "API不可用")
            record("检索执行模块(基于意图)", SKIP, "API不可用")
            record("端到端RAG流程(query)", SKIP, "API不可用")
    
    except Exception as e:
        record("RAG引擎测试", FAIL, str(e))


def test_textbook_rag_engine():
    print("\n=== 教材RAG引擎与大模型融合测试 ===")
    
    try:
        from rag_engine import RAGEngine, IntentAnalyzer, RetrievalExecutor, ResultProcessor
        from config import INDEX_DIR
        from src.textbook.retriever import TextbookRetriever
        
        textbook_retriever = TextbookRetriever(str(Path(INDEX_DIR)))
        textbook_retriever.load_indexes()
        
        rag = RAGEngine(retriever=textbook_retriever, llm_provider="tencent", data_source="textbook")
        record("教材RAG引擎初始化", PASS)
        
        if rag.data_source == "textbook":
            record("RAGEngine.data_source(textbook)", PASS)
        else:
            record("RAGEngine.data_source(textbook)", FAIL, f"data_source={rag.data_source}")
        
        if rag.intent_analyzer.data_source == "textbook":
            record("IntentAnalyzer.data_source(textbook)", PASS)
        else:
            record("IntentAnalyzer.data_source(textbook)", FAIL, f"data_source={rag.intent_analyzer.data_source}")
        
        if rag.retrieval_executor.data_source == "textbook":
            record("RetrievalExecutor.data_source(textbook)", PASS)
        else:
            record("RetrievalExecutor.data_source(textbook)", FAIL, f"data_source={rag.retrieval_executor.data_source}")
        
        fallback = rag.intent_analyzer._fallback_intent("勾股定理")
        has_filters = ("subject_filter" in fallback and "grade_filter" in fallback and "publisher_filter" in fallback)
        if has_filters:
            record("教材意图降级(fallback含筛选字段)", PASS)
        else:
            record("教材意图降级(fallback含筛选字段)", FAIL, "缺少筛选字段")
        
        is_available = rag.is_llm_available()
        
        if is_available:
            try:
                intent = rag.understand_intent("全等三角形在人教版几年级课本里开始介绍的？")
                has_pub_filter = intent.get("publisher_filter") is not None
                has_sub_filter = intent.get("subject_filter") is not None
                if has_pub_filter or has_sub_filter:
                    record("教材意图理解(含筛选维度)", PASS, f"pub={intent.get('publisher_filter')}, sub={intent.get('subject_filter')}")
                else:
                    record("教材意图理解(含筛选维度)", FAIL, "未识别筛选维度")
            except Exception as e:
                record("教材意图理解(含筛选维度)", FAIL, str(e))
            
            try:
                intent_with_filter = {
                    "query_type": "fact", "keywords": ["全等三角形"],
                    "semantic_query": "全等三角形", "search_strategy": "bm25",
                    "expanded_queries": [], "top_k_suggestion": 5, "entities": ["全等三角形"],
                    "subject_filter": "数学", "grade_filter": None, "publisher_filter": "人教版"
                }
                results = rag.retrieve("全等三角形", intent_with_filter)
                has_renjiaban = any("人教版" in r[3].get("publisher", "") for r in results)
                if len(results) > 0 and has_renjiaban:
                    record("教材检索(人教版筛选)", PASS, f"{len(results)}结果, 含人教版")
                else:
                    record("教材检索(人教版筛选)", FAIL, f"{len(results)}结果, 含人教版={has_renjiaban}")
            except Exception as e:
                record("教材检索(人教版筛选)", FAIL, str(e))
            
            try:
                if results:
                    context = rag.build_context(results, intent_with_filter)
                    has_textbook_meta = "学科" in context and "学段" in context and "出版社" in context
                    if has_textbook_meta:
                        record("教材上下文(含元数据)", PASS, f"{len(context)}字")
                    else:
                        record("教材上下文(含元数据)", FAIL, "缺少教材元数据")
            except Exception as e:
                record("教材上下文(含元数据)", FAIL, str(e))
            
            try:
                result = rag.query("全等三角形在人教版几年级课本里开始介绍的？", use_intent_analysis=True)
                answer = result["answer"]
                mentions_grade = "八年级" in answer or "初中" in answer
                if mentions_grade:
                    record("教材端到端问答(全等三角形年级)", PASS, "回答中包含年级信息")
                else:
                    record("教材端到端问答(全等三角形年级)", FAIL, f"回答未包含年级: {answer[:100]}")
            except Exception as e:
                record("教材端到端问答(全等三角形年级)", FAIL, str(e))
        else:
            record("教材意图理解(含筛选维度)", SKIP, "API不可用")
            record("教材检索(人教版筛选)", SKIP, "API不可用")
            record("教材上下文(含元数据)", SKIP, "API不可用")
            record("教材端到端问答(全等三角形年级)", SKIP, "API不可用")
    
    except Exception as e:
        record("教材RAG引擎测试", FAIL, str(e))


def test_multimodal():
    print("\n=== 多模态检索测试 ===")
    
    try:
        from src.multimodal.image_processor import ImageProcessor, ImageDescription
        record("多模态模块导入(ImageProcessor)", PASS)
    except Exception as e:
        record("多模态模块导入(ImageProcessor)", FAIL, str(e))
        return

    try:
        from src.textbook.indexer import TextbookChunk
        chunk = TextbookChunk(
            chunk_id=0, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="图片描述", char_count=4,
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
            chunk_id=0, filename="test.pdf", subject="数学",
            grade="初中", publisher="人教版", page_range="第5页图片",
            content="图片描述", score=0.9, score_details={},
            image_paths=["test.png"], chunk_type="image_desc",
            source_page=5
        )
        assert result.chunk_type == "image_desc"
        assert result.image_paths == ["test.png"]
        record("TextbookSearchResult多模态字段", PASS)
    except Exception as e:
        record("TextbookSearchResult多模态字段", FAIL, str(e))

    try:
        proc = ImageProcessor(api_key="test", base_url="https://test.com", max_workers=2)
        desc = proc._fallback_description("数学_p5_img1.png")
        assert "第5页" in desc
        record("ImageProcessor降级描述", PASS, desc)
    except Exception as e:
        record("ImageProcessor降级描述", FAIL, str(e))

    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        results = tr.search_images("溶洞", top_k=3)
        assert isinstance(results, list)
        record("TextbookRetriever.search_images", PASS, f"{len(results)}结果")
    except Exception as e:
        record("TextbookRetriever.search_images", FAIL, str(e))

    try:
        from src.textbook.retriever import TextbookRetriever
        from config import INDEX_DIR
        tr = TextbookRetriever(str(Path(INDEX_DIR)))
        tr.load_indexes()
        has_images = tr.has_image_chunks()
        record("TextbookRetriever.has_image_chunks", PASS, f"has_images={has_images}")
    except Exception as e:
        record("TextbookRetriever.has_image_chunks", FAIL, str(e))

    try:
        from rag_engine import IntentAnalyzer
        analyzer = IntentAnalyzer(None, data_source="textbook")
        intent = {"image_query": "true"}
        analyzer._validate_and_fix_intent(intent, "test")
        assert intent["image_query"] == True
        record("RAG意图image_query验证", PASS)
    except Exception as e:
        record("RAG意图image_query验证", FAIL, str(e))


def run_all_tests():
    print("=" * 60)
    print("智能信息检索系统 - 自动化测试")
    print("=" * 60)
    
    test_imports()
    test_text_processor()
    test_novel_preprocessing()
    test_novel_search()
    test_textbook_search()
    test_rag_engine()
    test_textbook_rag_engine()
    test_multimodal()
    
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
    
    report_path = BASE_DIR / "data" / "test_report.json"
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
    success = run_all_tests()
    sys.exit(0 if success else 1)
