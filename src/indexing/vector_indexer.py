from ..parsers.pdf_parser import DocumentBlock
import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Any
import json
from transformers import AutoTokenizer, AutoModel
import torch

class VectorIndexer:
    """向量索引管理器使用本地Embedding模型"""
    
    def __init__(
        self,
        persist_dir: str = "./data/database",   # 向量数据库保存路径
        embedding_model_name: str = "m3e-base"  # 本地模型：m3e-base / BAAI/bge-base-zh-v1.5
    ):
        # 初始化向量数据库
        self.client = chromadb.PersistentClient(
            path=persist_dir
        )
        
        # 加载本地模型
        self.embedding_enabled = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            print(f"加载本地Embedding模型: {embedding_model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                embedding_model_name,
                trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                embedding_model_name,
                trust_remote_code=True
            )
            self.model.to(self.device)
            self.embedding_enabled = True
            print(f"✅ 本地Embedding模型加载成功，device={self.device}")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            self.model = None
            self.tokenizer = None

        # 创建向量表名为document_blocks,使用余弦相似度
        self.collection = self.client.get_or_create_collection(
            name="document_blocks",
            metadata={"hnsw:space": "cosine"}
        )
    
    def _get_embedding(self, text: str) -> List[float]:
        """生成单个文本的embedding"""
        if not self.embedding_enabled or self.model is None or self.tokenizer is None:
            raise RuntimeError("Embedding模型未初始化")

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            hidden_states = getattr(outputs, "last_hidden_state", None)
            if hidden_states is None:
                raise RuntimeError("模型输出不包含last_hidden_state")
            embeddings = hidden_states.mean(dim=1).squeeze().tolist()

        return embeddings
    
    def create_index(self, blocks: List[DocumentBlock], doc_id: str):
        """创建索引"""
        if not blocks:
            return
            
        if not self.embedding_enabled:
            print("跳过向量索引：本地模型未加载")
            return
        
        ids = []
        embeddings = []
        metadatas = []
        documents = []
        seq = []
        sequence = 1
        
        for block in blocks:
            block_id = block.id
            block_content = block.content
            
            try:
                # 本地生成向量
                embedding = self._get_embedding(block_content)

            except Exception as e:
                print(f"向量嵌入失败：{e}")
                self.embedding_enabled = False
                return

            # 元数据
            metadata = {
                "seq":sequence,
                "doc_id": doc_id,
                "block_id": block.id,
                "type": block.type,
                "page_num": block.page_num,
                "bbox": json.dumps(block.bbox),# 坐标转为字符串
                "is_title": block.metadata.get("is_title", False),
                "parent_block": block.metadata.get("parent_block", ""),
                "chunk_index": block.metadata.get("chunk_index", 0),
                "content_preview": block_content[:100]# 内容预览
            }
            # 块序号，便于查找上下文
            sequence +=1
            seq.append(sequence)
            ids.append(block_id)
            embeddings.append(embedding)
            metadatas.append(metadata)
            documents.append(block_content)
        
        # 分批插入
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            end_idx = min(i + batch_size, len(ids))
            
            self.collection.add(
                ids=ids[i:end_idx],
                embeddings=embeddings[i:end_idx],
                metadatas=metadatas[i:end_idx],
                documents=documents[i:end_idx]
            )
        
        print(f"已索引 {len(ids)} 个文档块")
    
    def search(self, query: str, n_results: int = 10, filter_dict: Dict = None) -> List[Dict]:
        """搜索（本地向量化）"""
        if not self.embedding_enabled:
            print("向量检索不可用")
            return []
            
        try:
            # 查询向量
            query_embedding = self._get_embedding(query)

        except Exception as e:
            print(f"查询向量化失败：{e}")
            self.embedding_enabled = False
            return []

        # 向量搜索逻辑
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_dict,
            include=["documents", "metadatas", "distances"] # 需要返回block_content、metadatas、向量距离
        )
        
        formatted_results = []
        for i in range(len(results["ids"][0])):
            formatted_results.append({
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]
            })
        
        return formatted_results
    
    def delete_document(self, doc_id: str):
        """删除文档索引"""
        self.collection.delete(where={"doc_id": doc_id})
    
    def get_statistics(self):
        """获取索引数量(有多少个向量)"""
        return self.collection.count()