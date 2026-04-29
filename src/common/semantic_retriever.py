"""
语义检索模块 - 使用腾讯混元大模型Embedding API

当API不可用时，明确标记语义检索为不可用状态，而非静默降级到随机向量
"""
import json
import pickle
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from config import TENCENT_CONFIG, INDEX_DIR, RETRIEVAL_CONFIG

logger = logging.getLogger(__name__)

try:
    from tencentcloud.common import credential
    from tencentcloud.common.profile.client_profile import ClientProfile
    from tencentcloud.common.profile.http_profile import HttpProfile
    from tencentcloud.hunyuan.v20230901 import hunyuan_client, models
    TENCENT_SDK_AVAILABLE = True
except ImportError:
    TENCENT_SDK_AVAILABLE = False
    logger.warning("tencentcloud-sdk-python-hunyuan 未安装，语义检索将不可用")


class SemanticRetriever:
    
    EMBEDDING_DIM = 1024
    
    def __init__(self, secret_id: str = None, secret_key: str = None):
        self.secret_id = secret_id or TENCENT_CONFIG["secret_id"]
        self.secret_key = secret_key or TENCENT_CONFIG["secret_key"]
        
        self.client = None
        self.api_available = False
        
        if TENCENT_SDK_AVAILABLE and self.secret_id and self.secret_key:
            self._init_client()
        
        self.corpus: List[str] = []
        self.doc_metadata: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
    
    def _init_client(self):
        try:
            cred = credential.Credential(self.secret_id, self.secret_key)
            httpProfile = HttpProfile()
            httpProfile.endpoint = "hunyuan.tencentcloudapi.com"
            
            clientProfile = ClientProfile()
            clientProfile.httpProfile = httpProfile
            
            self.client = hunyuan_client.HunyuanClient(cred, TENCENT_CONFIG["region"], clientProfile)
            self.api_available = True
            logger.info("腾讯混元Embedding客户端初始化成功")
        except Exception as e:
            logger.error(f"腾讯混元客户端初始化失败: {e}")
            self.client = None
            self.api_available = False
    
    def _get_embedding(self, text: str) -> Optional[List[float]]:
        if not self.client:
            return None
        
        try:
            req = models.GetEmbeddingRequest()
            params = {
                "Input": text[:8000]
            }
            req.from_json_string(json.dumps(params))
            
            resp = self.client.GetEmbedding(req)
            return resp.Data[0].Embedding
        except Exception as e:
            logger.error(f"获取嵌入向量失败: {e}")
            return None
    
    def _batch_get_embeddings(self, texts: List[str]) -> Optional[np.ndarray]:
        if not self.api_available:
            logger.error("API不可用，无法构建语义索引。请配置腾讯混元API密钥。")
            return None
        
        embeddings = []
        total = len(texts)
        failed_count = 0
        
        for i, text in enumerate(texts):
            if (i + 1) % 10 == 0 or i == 0 or i == total - 1:
                logger.info(f"  Embedding进度: {i+1}/{total}")
            
            emb = self._get_embedding(text[:8000])
            if emb is not None:
                embeddings.append(emb)
            else:
                failed_count += 1
                embeddings.append([0.0] * self.EMBEDDING_DIM)
        
        if failed_count > 0:
            logger.warning(f"有 {failed_count}/{total} 个文档获取嵌入向量失败")
        
        if failed_count == total:
            logger.error("所有文档的嵌入向量获取均失败，语义索引不可用")
            return None
        
        return np.array(embeddings, dtype=np.float32)
    
    def build_index(self, documents: List[str], metadata: Optional[List[Dict]] = None):
        self.corpus = documents
        self.doc_metadata = metadata or [{} for _ in documents]
        
        logger.info(f"正在构建语义索引，文档数量: {len(documents)}")
        
        if not self.api_available:
            logger.error("API不可用，语义索引构建失败。系统将仅使用BM25检索。")
            self.embeddings = None
            return
        
        logger.info("使用腾讯混元Embedding API...")
        self.embeddings = self._batch_get_embeddings(documents)
        
        if self.embeddings is not None:
            logger.info("语义索引构建完成")
        else:
            logger.error("语义索引构建失败，系统将仅使用BM25检索")
    
    def search(self, query: str, top_k: int = None) -> List[Tuple[int, float, str, Dict]]:
        if self.embeddings is None:
            raise ValueError("语义索引不可用，请配置腾讯混元API密钥或使用BM25检索")
        
        top_k = top_k or RETRIEVAL_CONFIG["default_top_k"]
        
        query_embedding = self._get_embedding(query)
        
        if query_embedding is None:
            raise ValueError("无法获取查询的嵌入向量，请检查API配置")
        
        query_embedding = np.array(query_embedding, dtype=np.float32)
        
        doc_norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        doc_norms[doc_norms == 0] = 1
        normalized_embeddings = self.embeddings / doc_norms
        
        query_norm = np.linalg.norm(query_embedding)
        if query_norm > 0:
            query_embedding = query_embedding / query_norm
        
        similarities = np.dot(normalized_embeddings, query_embedding)
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if float(similarities[idx]) > 0:
                results.append((
                    int(idx),
                    float(similarities[idx]),
                    self.corpus[idx],
                    self.doc_metadata[idx]
                ))
        
        return results
    
    def is_available(self) -> bool:
        return self.embeddings is not None and self.api_available
    
    def save_index(self, path: str = None):
        path = path or str(Path(INDEX_DIR) / "semantic_index.pkl")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "corpus": self.corpus,
            "doc_metadata": self.doc_metadata,
            "embeddings": self.embeddings,
            "api_available": self.api_available
        }
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"语义索引已保存至: {path}")
    
    def load_index(self, path: str = None):
        path = path or str(Path(INDEX_DIR) / "semantic_index.pkl")
        
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            
            self.corpus = data["corpus"]
            self.doc_metadata = data["doc_metadata"]
            self.embeddings = data.get("embeddings")
            
            if not self.api_available and self.secret_id and self.secret_key and TENCENT_SDK_AVAILABLE:
                self._init_client()
                logger.info("索引加载后重新初始化API客户端")
            
            logger.info(f"语义索引已加载，文档数量: {len(self.corpus)}，API可用: {self.api_available}")
        except Exception as e:
            raise ValueError(f"语义索引加载失败 ({path}): {e}")
    
    def get_document(self, doc_id: int) -> Tuple[str, Dict]:
        if doc_id < 0 or doc_id >= len(self.corpus):
            raise IndexError(f"doc_id {doc_id} 超出范围 (0-{len(self.corpus)-1})")
        return self.corpus[doc_id], self.doc_metadata[doc_id]
    
    def get_corpus_size(self) -> int:
        return len(self.corpus)
