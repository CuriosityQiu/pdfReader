import os
import yaml
from typing import Dict, Any, List
from datetime import datetime

class MultiModalRAGSystem:
    """多模态RAG系统主类"""
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 初始化组件
        self.parser = None
        self.indexer = None
        self.retriever = None
        self.generator = None
        self.keyword_indexer = None
        
        # 状态跟踪
        self.loaded_docs = {}
    
    def initialize(self):
        """初始化系统"""
        from src.parsers.pdf_parser import PDFParser
        from src.parsers.text_splitter import SemanticTextSplitter
        from src.indexing.vector_indexer import VectorIndexer
        from src.indexing.keyword_indexer import KeywordIndexer
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.generation.verifiable_generator import VerifiableGenerator
        
        # 初始化组件
        self.parser = PDFParser
        self.text_splitter = SemanticTextSplitter(
            chunk_size=self.config.get("chunk_size", 500),
            chunk_overlap=self.config.get("chunk_overlap", 50)
        )
        generation_cfg = self.config.get("generation", {})
        self.indexer = VectorIndexer(
            persist_dir=self.config.get("vector_db_path", "./data/database"),
            embedding_model_name=generation_cfg.get("local_embedding_model", "BAAI/bge-base-zh-v1.5")
        )
        self.keyword_indexer = KeywordIndexer()
        self.retriever = HybridRetriever(self.indexer, self.keyword_indexer)
        self.generator = VerifiableGenerator(
            model_name=generation_cfg.get("llm_model"),
            api_key=generation_cfg.get("openai_api_key", ""),
            base_url=generation_cfg.get("openai_base_url", None)
        )
        
        print("系统初始化完成")
    
    def index_document(self, pdf_path: str) -> Dict[str, Any]:
        """索引文档"""
        print(f"开始索引文档: {pdf_path}")
        
        # 1. 解析文档
        parser = self.parser(pdf_path)
        raw_blocks = parser.parse()
        
        print(f"解析完成，共 {len(raw_blocks)} 个原始块")
        
        # 2. 文本分割
        split_blocks = self.text_splitter.split_document_blocks(raw_blocks)
        
        # 3. 合并相关块（解决跨页）
        final_blocks = self.text_splitter.merge_related_blocks(split_blocks)
        
        print(f"处理后块数: {len(final_blocks)}")
        
        # 4. 构建索引
        doc_id = parser.doc_id
        self.indexer.create_index(final_blocks, doc_id)
        
        # 5. 构建关键词索引
        self.keyword_indexer.build_index(final_blocks)
        
        # 记录文档信息
        self.loaded_docs[doc_id] = {
            "path": pdf_path,
            "block_count": len(final_blocks),
            "indexed_at": datetime.now().isoformat()
        }
        
        return {
            "doc_id": doc_id,
            "block_count": len(final_blocks),
            "status": "success"
        }
    
    def query(self, question: str, top_k: int = 10, 
             use_context: bool = True) -> Dict[str, Any]:
        """查询文档"""
        print(f"处理查询: {question}")
        
        # 1. 检索相关证据
        if use_context:
            evidence = self.retriever.retrieve_with_context(question, top_k=top_k)
        else:
            evidence = self.retriever.retrieve(question, top_k=top_k)
        
        print(f"检索到 {len(evidence)} 条证据")
        
        # 2. 生成答案
        result = self.generator.generate_answer(question, evidence)
        
        # 3. 添加证据详情
        result["evidence_details"] = [
            {
                "id": ev["id"],
                "content_preview": ev["content"][:200],
                "page": ev["metadata"].get("page_num", "N/A"),
                "type": ev["metadata"].get("type", "unknown"),
                "score": ev.get("combined_score", 0.0)
            }
            for ev in evidence[:5]  # 只显示前5条证据
        ]
        
        # 4. 计算引用准确率
        valid_citations = [c for c in result["citations"] if c.get("valid", False)]
        citation_accuracy = len(valid_citations) / len(result["citations"]) if result["citations"] else 1.0
        
        result["metrics"] = {
            "total_evidence": len(evidence),
            "citations_count": len(result["citations"]),
            "valid_citations": len(valid_citations),
            "citation_accuracy": citation_accuracy
        }
        
        return result
    
    def get_document_info(self, doc_id: str = None) -> Dict[str, Any]:
        """获取文档信息"""
        if doc_id:
            return self.loaded_docs.get(doc_id, {})
        return {
            "loaded_documents": len(self.loaded_docs),
            "documents": self.loaded_docs  # 返回完整的文档信息字典
        }