from ..parsers.pdf_parser import DocumentBlock
from rank_bm25 import BM25Okapi
import jieba
from typing import List, Dict

class KeywordIndexer:
    """关键词检索(BM25方法)"""
    
    def __init__(self):
        self.index = None
        self.block_data = []
        self.tokenized_docs = []
        
    def build_index(self, blocks: List[DocumentBlock]):
        """构建BM25索引"""
        self.block_data = blocks
        
        # 中文分词
        documents = [block.content for block in blocks]
        self.tokenized_docs = [list(jieba.cut(doc)) for doc in documents]
        
        # 构建BM25索引
        self.index = BM25Okapi(self.tokenized_docs)
        
    def search(self, query: str, n_results: int = 10) -> List[Dict]:
        """ 关键词搜索
            根据输入的query,匹配关键词相似度最高的n_results个blocks
        """
        if not self.index:
            return []
            
        # 查询分词
        tokenized_query = list(jieba.cut(query))
        
        # 计算相关度
        scores = self.index.get_scores(tokenized_query)
        
        # 获取Top N结果
        top_indices = sorted(
            range(len(scores)), 
            key=lambda i: scores[i], 
            reverse=True
        )[:n_results]
        
        results = []
        for idx in top_indices:
            block = self.block_data[idx]
            results.append({
                "id": block.id,
                "content": block.content,
                "metadata": {
                    "page_num": block.page_num,
                    "type": block.type,
                    "bbox": block.bbox
                },
                "score": scores[idx]
            })
        
        return results