"""
智能信息检索系统 - Streamlit Web界面

功能：
1. 智能问答（RAG）- 主入口
2. 小说检索
3. 教材检索（含多模态图片检索）
4. 系统管理

设计语言：书卷雅韵 - 以传统书卷、水墨为灵感的学术检索界面
避免主流AI化设计，采用暖色系、衬线字体、水墨留白美学
"""
import streamlit as st
import sys
import time
import html
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import STREAMLIT_CONFIG, INDEX_DIR
from src.novel.retriever import NovelRetriever
from src.textbook.retriever import TextbookRetriever
from rag_engine import RAGEngine

st.set_page_config(
    page_title=STREAMLIT_CONFIG["page_title"],
    page_icon=STREAMLIT_CONFIG["page_icon"],
    layout=STREAMLIT_CONFIG["layout"]
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;600;700;900&family=ZCOOL+XiaoWei&display=swap');

    :root {
        --ink: #2c2c2c;
        --ink-light: #5a5a5a;
        --parchment: #f5f0e8;
        --parchment-dark: #e8e0d0;
        --vermilion: #c23a2b;
        --vermilion-light: #e85d4e;
        --indigo: #2f5496;
        --indigo-light: #4a7ac7;
        --jade: #3a7d5c;
        --jade-light: #5aad7e;
        --amber: #c49a2a;
        --amber-light: #e0b94a;
        --cloud: #f8f6f2;
        --shadow: rgba(44, 44, 44, 0.08);
        --shadow-md: rgba(44, 44, 44, 0.12);
    }

    .stApp {
        background: var(--cloud);
    }

    .main-title {
        font-family: 'ZCOOL XiaoWei', 'Noto Serif SC', serif;
        font-size: 2.4rem;
        font-weight: 900;
        color: var(--ink);
        text-align: center;
        padding: 0.8rem 0 0.3rem 0;
        letter-spacing: 0.15em;
        position: relative;
    }
    .main-title::after {
        content: '';
        display: block;
        width: 120px;
        height: 3px;
        background: linear-gradient(90deg, transparent, var(--vermilion), transparent);
        margin: 0.5rem auto 0;
    }
    .main-subtitle {
        font-family: 'Noto Serif SC', serif;
        font-size: 0.85rem;
        color: var(--ink-light);
        text-align: center;
        letter-spacing: 0.3em;
        margin-bottom: 1.2rem;
    }

    .result-card {
        background: linear-gradient(135deg, var(--parchment) 0%, var(--parchment-dark) 100%);
        padding: 1rem 1.2rem;
        border-radius: 2px;
        margin-bottom: 0.6rem;
        border-left: 3px solid var(--vermilion);
        box-shadow: 1px 2px 6px var(--shadow);
        position: relative;
        transition: box-shadow 0.2s ease;
    }
    .result-card:hover {
        box-shadow: 2px 4px 12px var(--shadow-md);
    }

    .source-ref {
        color: var(--indigo);
        font-weight: 600;
        font-size: 0.88rem;
        font-family: 'Noto Serif SC', serif;
    }

    .intent-card {
        background: linear-gradient(135deg, #fff8e1 0%, #fff3cd 100%);
        padding: 0.8rem 1rem;
        border-radius: 2px;
        margin-bottom: 0.6rem;
        border-left: 3px solid var(--amber);
        box-shadow: 1px 2px 4px var(--shadow);
    }

    .timing-card {
        background: linear-gradient(135deg, #f3e5f5 0%, #e8d5ec 100%);
        padding: 0.8rem 1rem;
        border-radius: 2px;
        margin-bottom: 0.6rem;
        border-left: 3px solid var(--indigo);
        box-shadow: 1px 2px 4px var(--shadow);
    }

    .chat-message {
        padding: 0.8rem 1rem;
        border-radius: 2px;
        margin-bottom: 0.4rem;
        box-shadow: 1px 1px 4px var(--shadow);
        font-family: 'Noto Serif SC', serif;
    }
    .chat-user {
        background: linear-gradient(135deg, #e3f2fd 0%, #d0e4f7 100%);
        text-align: right;
        border-right: 3px solid var(--indigo);
    }
    .chat-assistant {
        background: linear-gradient(135deg, #e8f5e9 0%, #d4edda 100%);
        text-align: left;
        border-left: 3px solid var(--jade);
    }

    .section-title {
        font-family: 'ZCOOL XiaoWei', 'Noto Serif SC', serif;
        font-size: 1.5rem;
        color: var(--ink);
        border-bottom: 2px solid var(--parchment-dark);
        padding-bottom: 0.3rem;
        margin-bottom: 1rem;
    }

    .stat-card {
        background: var(--parchment);
        padding: 0.6rem 0.8rem;
        border-radius: 2px;
        border: 1px solid var(--parchment-dark);
        text-align: center;
    }

    .ink-divider {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--ink-light), transparent);
        margin: 1.2rem 0;
    }

    div[data-testid="stTabs"] button {
        font-family: 'Noto Serif SC', serif;
        font-size: 0.95rem;
        letter-spacing: 0.05em;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        border-bottom-color: var(--vermilion) !important;
        color: var(--vermilion) !important;
    }

    .stButton > button[kind="primary"] {
        background: var(--vermilion);
        color: white;
        border: none;
        font-family: 'Noto Serif SC', serif;
        letter-spacing: 0.1em;
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--vermilion-light);
        box-shadow: 0 2px 8px rgba(194, 58, 43, 0.3);
    }

    .stSelectbox label, .stCheckbox label, .stRadio label {
        font-family: 'Noto Serif SC', serif;
        font-size: 0.88rem;
        color: var(--ink-light);
    }

    .stMetric label {
        font-family: 'Noto Serif SC', serif;
        font-size: 0.8rem;
        color: var(--ink-light);
    }
    .stMetric [data-testid="stMetricValue"] {
        font-family: 'Noto Serif SC', serif;
        color: var(--ink);
    }

    .st-expander header {
        font-family: 'Noto Serif SC', serif;
        font-size: 0.9rem;
    }

    .stAlert {
        font-family: 'Noto Serif SC', serif;
    }

    @media (max-width: 768px) {
        .main-title { font-size: 1.6rem; }
        .main-subtitle { font-size: 0.75rem; }
        .result-card { padding: 0.7rem; }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def init_system():
    novel_retriever = NovelRetriever(INDEX_DIR)
    novel_retriever.load_indexes()

    textbook_retriever = TextbookRetriever(INDEX_DIR)
    textbook_retriever.load_indexes()

    rag_novel = RAGEngine(retriever=novel_retriever, data_source="novel")
    rag_textbook = RAGEngine(retriever=textbook_retriever, data_source="textbook")

    novel_loaded = len(novel_retriever.chunks) > 0
    textbook_loaded = len(textbook_retriever.chunks) > 0

    return novel_retriever, textbook_retriever, rag_novel, rag_textbook, novel_loaded, textbook_loaded


def render_novel_search_page(novel_retriever, novel_loaded):
    st.markdown('<div class="section-title">小说检索</div>', unsafe_allow_html=True)

    novel_stats = novel_retriever.get_statistics()

    col_query, col_btn = st.columns([5, 1])
    with col_query:
        query = st.text_input(
            "输入查询内容",
            placeholder="例如：贾宝玉的性格特点、孙悟空大闹天宫...",
            label_visibility="collapsed",
            key="novel_search_query"
        )
    with col_btn:
        search_button = st.button("检 索", type="primary", use_container_width=True, key="novel_search_btn")

    col_mode, col_novel, col_topk = st.columns([1, 2, 1])
    with col_mode:
        search_mode = st.selectbox(
            "检索模式",
            ["hybrid", "bm25", "exact", "sentence", "semantic"],
            format_func=lambda x: {
                "hybrid": "混合检索",
                "bm25": "关键词",
                "exact": "精确匹配",
                "sentence": "关键句",
                "semantic": "语义"
            }[x],
            key="novel_search_mode"
        )
    with col_novel:
        if novel_stats["novels"]:
            novel_filter = st.selectbox(
                "小说筛选",
                ["全部"] + novel_stats["novels"],
                key="novel_filter_select"
            )
        else:
            novel_filter = "全部"
    with col_topk:
        top_k = st.selectbox("结果数", [3, 5, 10, 15, 20], index=1, key="novel_top_k")

    with st.expander("高级选项"):
        col_kw, col_logic = st.columns([3, 1])
        with col_kw:
            multi_keywords = st.text_input(
                "多关键词（逗号分隔）",
                placeholder="例如：宝玉,黛玉",
                key="novel_multi_kw"
            )
        with col_logic:
            keyword_logic = st.radio(
                "组合逻辑",
                ["AND", "OR"],
                format_func=lambda x: "AND（同时）" if x == "AND" else "OR（任一）",
                key="novel_kw_logic",
                horizontal=True
            )

        if search_mode == "hybrid" and novel_retriever.hybrid_retriever:
            col_w1, col_w2 = st.columns(2)
            with col_w1:
                bm25_weight = st.slider("BM25权重", 0.0, 1.0, 0.4, 0.1, key="novel_bm25_w")
            with col_w2:
                semantic_weight = st.slider("语义权重", 0.0, 1.0, 0.6, 0.1, key="novel_sem_w")
            novel_retriever.hybrid_retriever.set_weights(bm25_weight, semantic_weight)

    if query and search_button:
        if not novel_loaded:
            st.error("请先在「系统管理」页面构建索引！")
        else:
            for k in list(st.session_state.keys()):
                if k.startswith("novel_text_"):
                    del st.session_state[k]
            with st.spinner("检索中..."):
                start_time = time.time()
                nf = novel_filter if novel_filter != "全部" else None
                if search_mode == "sentence":
                    results = novel_retriever.search_sentence(query, top_k=top_k, novel_filter=nf)
                elif multi_keywords and multi_keywords.strip():
                    keywords = [k.strip() for k in multi_keywords.split(",") if k.strip()]
                    if len(keywords) > 1:
                        results = novel_retriever.search_keywords(keywords, mode=search_mode, top_k=top_k, logic=keyword_logic, novel_filter=nf)
                    else:
                        results = novel_retriever.search(query=query, mode=search_mode, top_k=top_k, novel_filter=nf)
                else:
                    results = novel_retriever.search(query=query, mode=search_mode, top_k=top_k, novel_filter=nf)
                search_time = time.time() - start_time
            st.session_state["_novel_results"] = results
            st.session_state["_novel_search_time"] = search_time
            st.session_state["_novel_result_mode"] = search_mode

    if "_novel_results" in st.session_state and st.session_state["_novel_results"] is not None:
        results = st.session_state["_novel_results"]
        search_time = st.session_state.get("_novel_search_time", 0)
        result_mode = st.session_state.get("_novel_result_mode", "hybrid")

        st.markdown('<hr class="ink-divider">', unsafe_allow_html=True)

        mode_names = {
            "hybrid": "混合检索", "bm25": "关键词检索",
            "exact": "精确匹配", "sentence": "关键句查找", "semantic": "语义检索"
        }

        st.subheader(f"检索结果 ({mode_names.get(result_mode, result_mode)})")
        st.info(f"找到 {len(results)} 个相关结果，耗时 {search_time:.3f} 秒")

        if not results:
            st.warning("未找到相关结果，请尝试其他查询词")
        else:
            for i, r in enumerate(results, 1):
                with st.container():
                    source = r.novel_title
                    chunk_id = r.chunk_id + 1

                    st.markdown(f"""
                    <div class="result-card">
                        <strong>结果 #{i}</strong> |
                        <span class="source-ref">来源: {html.escape(source)}</span> |
                        章节: {html.escape(r.chapter_title)} |
                        片段: 第{chunk_id}段
                    </div>
                    """, unsafe_allow_html=True)

                    col1, col2 = st.columns([4, 1])
                    with col1:
                        display_text = r.content[:500] + "..." if len(r.content) > 500 else r.content
                        st.text_area(
                            "内容",
                            display_text,
                            height=120,
                            key=f"novel_text_{i}",
                            disabled=True,
                            label_visibility="collapsed"
                        )
                    with col2:
                        st.metric("综合得分", f"{r.score:.4f}")
                        if "bm25_score" in r.score_details:
                            st.metric("BM25", f"{r.score_details['bm25_score']:.4f}")
                        if "semantic_score" in r.score_details:
                            st.metric("语义", f"{r.score_details['semantic_score']:.4f}")

                    if r.context_before or r.context_after:
                        with st.expander("上下文"):
                            if r.context_before:
                                st.markdown(f"**前文：** {r.context_before}")
                            if r.context_after:
                                st.markdown(f"**后文：** {r.context_after}")


def render_textbook_search_page(textbook_retriever, textbook_loaded):
    st.markdown('<div class="section-title">教材检索</div>', unsafe_allow_html=True)

    tb_stats = textbook_retriever.get_statistics()

    col_query, col_btn = st.columns([5, 1])
    with col_query:
        query = st.text_input(
            "输入查询内容",
            placeholder="例如：勾股定理、光合作用、溶洞地貌图片...",
            label_visibility="collapsed",
            key="tb_search_query"
        )
    with col_btn:
        search_button = st.button("检 索", type="primary", use_container_width=True, key="tb_search_btn")

    col_mode, col_subj, col_grade, col_pub = st.columns([1, 1, 1, 1])
    with col_mode:
        search_mode = st.selectbox(
            "检索模式",
            ["hybrid", "bm25", "exact", "semantic"],
            format_func=lambda x: {
                "hybrid": "混合检索",
                "bm25": "关键词",
                "exact": "精确匹配",
                "semantic": "语义"
            }[x],
            key="tb_search_mode"
        )
    with col_subj:
        if tb_stats["subjects"]:
            subject_filter = st.selectbox(
                "学科",
                ["全部"] + tb_stats["subjects"],
                key="tb_subject_filter"
            )
        else:
            subject_filter = "全部"
    with col_grade:
        if tb_stats["grades"]:
            grade_filter = st.selectbox(
                "学段",
                ["全部"] + tb_stats["grades"],
                key="tb_grade_filter"
            )
        else:
            grade_filter = "全部"
    with col_pub:
        publishers = tb_stats.get("publishers", [])
        if publishers:
            publisher_filter = st.selectbox(
                "出版社",
                ["全部"] + publishers,
                key="tb_publisher_filter"
            )
        else:
            publisher_filter = "全部"

    col_img, col_topk = st.columns([1, 1])
    with col_img:
        image_only = st.checkbox("仅搜索图片", value=False, key="tb_image_only",
                                  help="勾选后仅检索图片描述和渲染页面相关的chunks")
    with col_topk:
        top_k = st.selectbox("结果数", [3, 5, 10, 15, 20], index=1, key="tb_top_k")

    with st.expander("高级选项"):
        col_kw, col_logic = st.columns([3, 1])
        with col_kw:
            tb_multi_keywords = st.text_input(
                "多关键词（逗号分隔）",
                placeholder="例如：勾股定理,直角三角形",
                key="tb_multi_kw"
            )
        with col_logic:
            tb_keyword_logic = st.radio(
                "组合逻辑",
                ["AND", "OR"],
                format_func=lambda x: "AND（同时）" if x == "AND" else "OR（任一）",
                key="tb_kw_logic",
                horizontal=True
            )

        if search_mode == "hybrid" and textbook_retriever.hybrid_retriever:
            col_w1, col_w2 = st.columns(2)
            with col_w1:
                bm25_weight = st.slider("BM25权重", 0.0, 1.0, 0.4, 0.1, key="tb_bm25_w")
            with col_w2:
                semantic_weight = st.slider("语义权重", 0.0, 1.0, 0.6, 0.1, key="tb_sem_w")
            textbook_retriever.hybrid_retriever.set_weights(bm25_weight, semantic_weight)

    if query and search_button:
        if not textbook_loaded:
            st.error("请先在「系统管理」页面构建教材索引！")
        else:
            for k in list(st.session_state.keys()):
                if k.startswith("tb_text_"):
                    del st.session_state[k]
            with st.spinner("检索中..."):
                start_time = time.time()
                sf = subject_filter if subject_filter != "全部" else None
                gf = grade_filter if grade_filter != "全部" else None
                pf = publisher_filter if publisher_filter != "全部" else None
                if image_only:
                    if tb_multi_keywords and tb_multi_keywords.strip():
                        keywords = [k.strip() for k in tb_multi_keywords.split(",") if k.strip()]
                        combined_q = " ".join(keywords) if len(keywords) > 1 else query
                    else:
                        combined_q = query
                    results = textbook_retriever.search_images(
                        combined_q, mode=search_mode, top_k=top_k,
                        subject_filter=sf, grade_filter=gf, publisher_filter=pf
                    )
                elif tb_multi_keywords and tb_multi_keywords.strip():
                    keywords = [k.strip() for k in tb_multi_keywords.split(",") if k.strip()]
                    if len(keywords) > 1:
                        results = textbook_retriever.search_keywords(keywords, mode=search_mode, top_k=top_k, logic=tb_keyword_logic,
                                                                       subject_filter=sf, grade_filter=gf, publisher_filter=pf)
                    else:
                        results = textbook_retriever.search(
                            query, mode=search_mode, top_k=top_k,
                            subject_filter=sf, grade_filter=gf, publisher_filter=pf
                        )
                else:
                    results = textbook_retriever.search(
                        query, mode=search_mode, top_k=top_k,
                        subject_filter=sf, grade_filter=gf, publisher_filter=pf
                    )
                search_time = time.time() - start_time
            st.session_state["_tb_results"] = results
            st.session_state["_tb_search_time"] = search_time
            st.session_state["_tb_result_mode"] = search_mode
            st.session_state["_tb_image_only"] = image_only
            filter_desc = ""
            if subject_filter != "全部":
                filter_desc += f" | 学科: {subject_filter}"
            if grade_filter != "全部":
                filter_desc += f" | 学段: {grade_filter}"
            if publisher_filter != "全部":
                filter_desc += f" | 出版社: {publisher_filter}"
            st.session_state["_tb_filter_desc"] = filter_desc

    if "_tb_results" in st.session_state and st.session_state["_tb_results"] is not None:
        results = st.session_state["_tb_results"]
        search_time = st.session_state.get("_tb_search_time", 0)
        result_mode = st.session_state.get("_tb_result_mode", "hybrid")
        image_only = st.session_state.get("_tb_image_only", False)
        filter_desc = st.session_state.get("_tb_filter_desc", "")

        st.markdown('<hr class="ink-divider">', unsafe_allow_html=True)

        mode_names = {
            "bm25": "关键词检索", "exact": "精确匹配",
            "hybrid": "混合检索", "semantic": "语义检索"
        }

        st.subheader(f"检索结果 ({mode_names.get(result_mode, result_mode)}{filter_desc})")
        st.info(f"找到 {len(results)} 个相关结果，耗时 {search_time:.3f} 秒")

        if not results:
            st.warning("未找到相关结果，请尝试其他查询词或调整筛选条件")
        else:
            for i, r in enumerate(results, 1):
                with st.container():
                    st.markdown(f"""
                    <div class="result-card">
                        <strong>结果 #{i}</strong> |
                        <span class="source-ref">教材: {html.escape(r.filename)}</span> |
                        学科: {html.escape(r.subject)} | 学段: {html.escape(r.grade)} | {html.escape(r.page_range)}
                    </div>
                    """, unsafe_allow_html=True)

                    col1, col2 = st.columns([4, 1])
                    with col1:
                        display_text = r.content[:500] + "..." if len(r.content) > 500 else r.content
                        chunk_type_label = ""
                        if r.chunk_type == "image_desc":
                            chunk_type_label = " [图片描述]"
                        elif r.chunk_type == "page_render":
                            chunk_type_label = " [页面渲染]"
                        st.text_area(
                            f"内容{chunk_type_label}",
                            display_text,
                            height=120,
                            key=f"tb_text_{i}",
                            disabled=True,
                            label_visibility="collapsed" if not chunk_type_label else "visible"
                        )
                    with col2:
                        st.metric("综合得分", f"{r.score:.4f}")
                        if "bm25_score" in r.score_details:
                            st.metric("BM25", f"{r.score_details['bm25_score']:.4f}")

                    if r.image_paths:
                        with st.expander(f"关联图片 ({len(r.image_paths)}张)", expanded=image_only):
                            for img_idx, img_path in enumerate(r.image_paths[:6]):
                                img_file = Path(img_path)
                                if img_file.exists():
                                    st.image(str(img_file),
                                             caption=f"图片 {img_idx+1} - {img_file.name}",
                                             width=400)
                                else:
                                    st.caption(f"图片 {img_idx+1}: {img_file.name} (文件不存在)")
                            if len(r.image_paths) > 6:
                                st.caption(f"还有 {len(r.image_paths) - 6} 张图片未显示")

                    if r.context_before or r.context_after:
                        with st.expander("上下文"):
                            if r.context_before:
                                st.markdown(f"**前文：** {r.context_before}")
                            if r.context_after:
                                st.markdown(f"**后文：** {r.context_after}")


def render_rag_page(rag_novel, rag_textbook, novel_loaded, textbook_loaded):
    st.markdown('<div class="section-title">智能问答</div>', unsafe_allow_html=True)
    st.caption("输入自然语言问题，系统将自动理解意图、检索相关内容并生成回答")

    col_ds, col_llm, col_intent, col_detail = st.columns([1, 1, 1, 1])
    with col_ds:
        data_source = st.selectbox(
            "数据源",
            ["textbook", "novel"],
            format_func=lambda x: {"novel": "小说", "textbook": "教材"}[x],
            key="rag_data_source"
        )
    with col_llm:
        llm_provider = st.selectbox(
            "大模型",
            ["tencent", "deepseek"],
            format_func=lambda x: {"tencent": "腾讯混元", "deepseek": "DeepSeek"}[x],
            key="llm_provider_select"
        )
    with col_intent:
        use_intent = st.checkbox("意图理解", value=True, key="use_intent",
                                 help="使用大模型分析查询意图，动态调整检索策略")
    with col_detail:
        show_process = st.checkbox("思考过程", value=True, key="show_process",
                                   help="展示意图理解、检索策略、耗时等信息")

    rag = rag_novel if data_source == "novel" else rag_textbook
    source_loaded = novel_loaded if data_source == "novel" else textbook_loaded

    try:
        if rag.llm_provider != llm_provider:
            rag.set_llm_provider(llm_provider)
    except ValueError as e:
        st.warning(f"切换大模型失败: {e}")

    llm_available = rag.is_llm_available()
    if not llm_available:
        st.error(f"{llm_provider.upper()} API未配置，请前往「系统管理」页面检查配置")
    else:
        st.success(f"{llm_provider.upper()} API已就绪")

    if f"_chat_history_{data_source}" not in st.session_state:
        st.session_state[f"_chat_history_{data_source}"] = []

    chat_history = st.session_state[f"_chat_history_{data_source}"]

    for msg in chat_history:
        role = msg["role"]
        css_class = "chat-user" if role == "user" else "chat-assistant"
        icon = "你" if role == "user" else "答"
        label = "你" if role == "user" else "助手"
        st.markdown(f"""
        <div class="chat-message {css_class}">
            <strong>{label}：</strong><br/>
            {html.escape(msg['content'])}
        </div>
        """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([5, 1, 1])
    with col1:
        question = st.text_input(
            "输入你的问题",
            placeholder="例如：有很多溶洞的照片出现在地理教材的第几册？",
            label_visibility="collapsed",
            key="rag_question"
        )
    with col2:
        ask_button = st.button("提 问", type="primary", use_container_width=True, key="ask_btn")
    with col3:
        if st.button("清 空", use_container_width=True, key="clear_history"):
            rag.clear_history()
            st.session_state[f"_chat_history_{data_source}"] = []
            st.rerun()

    if question and ask_button:
        if not source_loaded:
            st.error("请先在「系统管理」页面构建索引！")
        elif not llm_available:
            st.error(f"{llm_provider.upper()} API未配置，无法使用智能问答功能！")
        else:
            st.markdown(f"""
            <div class="chat-message chat-user">
                <strong>你：</strong><br/>
                {html.escape(question)}
            </div>
            """, unsafe_allow_html=True)

            intent_result = None
            results = []
            context = ""
            intent_time = 0
            retrieve_time = 0
            generate_time = 0

            if show_process:
                process_container = st.container()
                with process_container:
                    step1 = st.empty()
                    step2 = st.empty()
                    step3 = st.empty()

            with st.spinner("正在理解您的问题..."):
                if use_intent:
                    t0 = time.time()
                    intent_result = rag.understand_intent(question)
                    intent_time = time.time() - t0

                    if show_process:
                        query_type_names = {
                            "fact": "事实查询", "analysis": "分析类",
                            "summary": "摘要类", "comparison": "比较类",
                            "exploration": "探索类", "other": "其他"
                        }
                        qt = intent_result.get("query_type", "other")
                        strategy = intent_result.get("search_strategy", "hybrid")
                        kw = intent_result.get("keywords", [])
                        step1.markdown(f"""
                        <div class="intent-card">
                            <strong>意图理解</strong>（耗时 {intent_time:.1f}s）<br/>
                            查询类型: {html.escape(query_type_names.get(qt, qt))} |
                            检索策略: {html.escape(strategy)} |
                            核心关键词: {html.escape(', '.join(kw))} |
                            图片查询: {'是' if intent_result.get('image_query') else '否'}
                        </div>
                        """, unsafe_allow_html=True)

            with st.spinner("正在检索相关内容..."):
                t0 = time.time()
                results = rag.retrieve(question, intent_result)
                retrieve_time = time.time() - t0

                if show_process:
                    step2.markdown(f"""
                    <div class="timing-card">
                        <strong>检索执行</strong>（耗时 {retrieve_time:.1f}s）<br/>
                        检索到 {len(results)} 个相关片段
                    </div>
                    """, unsafe_allow_html=True)

            context = rag.build_context(results, intent_result)

            with st.spinner("正在生成回答..."):
                t0 = time.time()
                answer = rag.generate_answer(question, context, intent=intent_result)
                generate_time = time.time() - t0

                if show_process:
                    step3.markdown(f"""
                    <div class="timing-card">
                        <strong>回答生成</strong>（耗时 {generate_time:.1f}s）<br/>
                        LLM: {llm_provider.upper()} |
                        总耗时: {intent_time + retrieve_time + generate_time:.1f}s
                    </div>
                    """, unsafe_allow_html=True)

            if not answer.startswith("[错误]"):
                rag.add_to_history(question, answer)

            st.markdown(f"""
            <div class="chat-message chat-assistant">
                <strong>助手：</strong><br/>
                {html.escape(answer)}
            </div>
            """, unsafe_allow_html=True)

            chat_history.append({"role": "user", "content": question})
            chat_history.append({"role": "assistant", "content": answer})

            image_paths_in_results = []
            if results:
                for r in results:
                    if len(r) > 3 and isinstance(r[3], dict):
                        for p in r[3].get("image_paths", []):
                            if p and p not in image_paths_in_results:
                                image_paths_in_results.append(p)

            if image_paths_in_results:
                img_expanded = intent_result.get("image_query", False) if isinstance(intent_result, dict) else False
                with st.expander(f"相关图片 ({len(image_paths_in_results)}张)", expanded=img_expanded):
                    for img_idx, img_path in enumerate(image_paths_in_results[:10]):
                        img_file = Path(img_path)
                        if img_file.exists():
                            st.image(str(img_file),
                                     caption=f"图片 {img_idx+1} - {img_file.name}",
                                     width=400)
                        else:
                            st.caption(f"图片 {img_idx+1}: {img_file.name} (文件不存在)")
                    if len(image_paths_in_results) > 10:
                        st.caption(f"还有 {len(image_paths_in_results) - 10} 张图片未显示")

            with st.expander("检索详情"):
                col_ctx, col_exp = st.columns(2)
                with col_ctx:
                    if context:
                        st.text_area("检索上下文", context[:3000], height=200, key="rag_ctx_detail")
                with col_exp:
                    if intent_result and intent_result.get("expanded_queries"):
                        st.markdown("**扩展查询：**")
                        for eq in intent_result["expanded_queries"]:
                            st.markdown(f"- {html.escape(eq)}")


def render_admin_page(novel_retriever, textbook_retriever, rag_novel, rag_textbook, novel_loaded, textbook_loaded):
    st.markdown('<div class="section-title">系统管理</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("小说索引")
        novel_stats = novel_retriever.get_statistics()
        st.metric("小说片段数量", novel_stats["total_chunks"])
        st.metric("小说数量", novel_stats["total_novels"])
        st.metric("索引状态", "已就绪" if novel_loaded else "未构建")
        st.metric("BM25", "已就绪" if novel_stats["bm25_available"] else "未构建")
        st.metric("语义检索", "已就绪" if novel_stats["semantic_available"] else "未构建")

    with col2:
        st.subheader("教材索引")
        tb_stats = textbook_retriever.get_statistics()
        st.metric("教材片段数量", tb_stats["total_chunks"])
        st.metric("教材数量", tb_stats["total_textbooks"])
        st.metric("索引状态", "已就绪" if textbook_loaded else "未构建")
        st.metric("BM25", "已就绪" if tb_stats["bm25_available"] else "未构建")
        st.metric("语义检索", "已就绪" if tb_stats["semantic_available"] else "未构建")
        st.metric("学科数", tb_stats["total_subjects"])
        st.metric("学段数", tb_stats["total_grades"])

    st.markdown('<hr class="ink-divider">', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("构建索引", type="primary", use_container_width=True):
            st.info("请通过命令行运行 `python init_system.py` 构建索引")
    with col2:
        if st.button("重建索引（清除旧索引）"):
            for f in Path(INDEX_DIR).glob("*.pkl"):
                os.remove(f)
            for f in Path(INDEX_DIR).glob("*.json"):
                os.remove(f)
            st.cache_resource.clear()
            st.toast("旧索引已清除，请运行 `python init_system.py` 重新构建")
            time.sleep(1.5)
            st.rerun()

    st.markdown('<hr class="ink-divider">', unsafe_allow_html=True)

    st.subheader("API配置状态")
    col_api1, col_api2, col_api3 = st.columns(3)

    with col_api1:
        from config import TENCENT_CONFIG
        tencent_ok = bool(TENCENT_CONFIG.get("secret_id")) and bool(TENCENT_CONFIG.get("secret_key"))
        st.metric("腾讯混元", "已配置" if tencent_ok else "未配置")

    with col_api2:
        deepseek_ok = bool(rag_novel.deepseek_api_key) or bool(rag_textbook.deepseek_api_key)
        st.metric("DeepSeek", "已配置" if deepseek_ok else "未配置")

    with col_api3:
        from config import SILICONFLOW_CONFIG
        sf_ok = bool(SILICONFLOW_CONFIG.get("api_key"))
        st.metric("SiliconFlow VLM", "已配置" if sf_ok else "未配置")

    st.markdown('<hr class="ink-divider">', unsafe_allow_html=True)

    st.subheader("使用说明")
    st.markdown("""
    ### 系统架构

    ```
    用户问题 → 意图理解(LLM) → 检索执行(BM25+语义) → 上下文构建 → 回答生成(LLM)
    ```

    ### 功能说明

    1. **智能问答**：基于RAG架构，自动理解问题意图，检索相关内容，生成自然语言回答（推荐首选）
    2. **小说检索**：支持BM25关键词检索、语义检索、混合检索，可按小说筛选
    3. **教材检索**：关键词检索教材内容，可按学科、学段和出版社筛选，支持图片检索
    4. **多模态检索**：在教材检索中勾选"仅搜索图片"，或使用智能问答描述图片特征

    ### 首次使用

    1. 运行 `python init_system.py` 构建索引
    2. 切换到「智能问答」页面开始提问
    3. 确保已配置至少一个LLM的API密钥
    """)


def main():
    st.markdown('<div class="main-title">智能信息检索系统</div>', unsafe_allow_html=True)
    st.markdown('<div class="main-subtitle">典 籍 智 检</div>', unsafe_allow_html=True)

    novel_retriever, textbook_retriever, rag_novel, rag_textbook, novel_loaded, textbook_loaded = init_system()

    tab1, tab2, tab3, tab4 = st.tabs(["智能问答", "小说检索", "教材检索", "系统管理"])

    with tab1:
        render_rag_page(rag_novel, rag_textbook, novel_loaded, textbook_loaded)

    with tab2:
        render_novel_search_page(novel_retriever, novel_loaded)

    with tab3:
        render_textbook_search_page(textbook_retriever, textbook_loaded)

    with tab4:
        render_admin_page(novel_retriever, textbook_retriever, rag_novel, rag_textbook, novel_loaded, textbook_loaded)


if __name__ == "__main__":
    main()
