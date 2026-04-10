from typing import List, Dict, Any
import numpy as np

class HybridRetriever:
    """混合检索器（向量+关键词）（既要求语义又要求关键词）"""
    
    def __init__(self, vector_indexer, keyword_indexer=None):
        self.vector_indexer = vector_indexer
        self.keyword_indexer = keyword_indexer
        
    def retrieve(self, query: str, top_k: int = 10, 
                 use_rerank: bool = False) -> List[Dict]:
        """混合检索"""
        # 1. 向量检索
        vector_results = self.vector_indexer.search(query, n_results=top_k*2)
        
        # 2. 关键词检索
        keyword_results = []
        if self.keyword_indexer:
            keyword_results = self.keyword_indexer.search(query, n_results=top_k)
        
        # 3. 结果融合
        all_results = self._fuse_results(vector_results, keyword_results)
        
        # 4. 去重
        unique_results = self._deduplicate_results(all_results)
        
        # 5. 重排序
        if use_rerank:
            unique_results = self._rerank_results(query, unique_results)
        
        return unique_results[:top_k]
    
    def _fuse_results(self, vec_results: List, kw_results: List) -> List:
        """融合向量和关键词检索结果"""
        fused = {}
        
        # 添加向量结果
        for result in vec_results:
            block_id = result["id"]
            if block_id not in fused:
                fused[block_id] = {
                    "id": block_id,
                    "content": result["content"],
                    "metadata": result["metadata"],
                    "scores": {
                        "vector": result["score"],
                        "keyword": 0.0
                    }
                }
        
        # 添加关键词结果
        for result in kw_results:
            block_id = result["id"]
            if block_id in fused:
                fused[block_id]["scores"]["keyword"] = result["score"]
            else:
                fused[block_id] = {
                    "id": block_id,
                    "content": result["content"],
                    "metadata": result["metadata"],
                    "scores": {
                        "vector": 0.0,
                        "keyword": result["score"]
                    }
                }
        
        # 计算综合得分
        for block_id, data in fused.items():
            vec_score = data["scores"]["vector"]
            kw_score = data["scores"]["keyword"]
            
            # 加权平均（可调整权重）
            combined_score = 0.7 * vec_score + 0.3 * kw_score
            data["combined_score"] = combined_score
        
        return list(fused.values())
    
    def _deduplicate_results(self, results: List[Dict]) -> List[Dict]:
        """去重（基于内容和位置）"""
        seen_contents = set()
        unique_results = []
        
        for result in results:
            content = result["content"]
            page = result["metadata"].get("page_num", 0)
            
            # 创建唯一标识(包括页码和内容)
            # 通过content_key 就可以实现去除同一页中的重复内容
            content_key = f"{page}_{hash(content) % 10000}"
            
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                unique_results.append(result)
        
        return unique_results
    
    def _rerank_results(self, query: str, results: List[Dict]) -> List[Dict]:
        """简单重排序（基于查询相关性）"""
        # 这里可以使用更复杂的重排序模型

        query_terms = set(query.lower().split())
        
        for result in results:
            content = result["content"].lower()
            
            # 计算词重叠
            content_terms = set(content.split())
            # 获得提问词和文本块中关键词的重叠数
            overlap = len(query_terms.intersection(content_terms))
            
            # 调整分数
            result["combined_score"] *= (1 + 0.1 * overlap)
        
        # 按新分数排序
        return sorted(results, key=lambda x: x["combined_score"], reverse=True)
    

    # 为搜索到的文本块，添加上下文，避免断章取义
    def retrieve_with_context(self, query: str, top_k: int = 10) -> List[Dict]:
        """检索并添加上下文块"""
        # 1. 获取初始结果
        initial_results = self.retrieve(query, top_k=top_k)
        
        # 2. 为每个结果添加上下文
        enhanced_results = []
        for result in initial_results:
            enhanced = self._add_context_blocks(result)
            enhanced_results.append(enhanced)
        
        return enhanced_results
    
    # def _add_context_blocks(self, result: Dict, context_size: int = 2) -> Dict:
    #     """为检索结果添加上下文块"""
    #     metadata = result["metadata"]
    #     block_id = result["id"]
    #     page_num = metadata["page_num"]
    #     doc_id = metadata.get("doc_id", "")
        
    #     # 查找相邻块
    #     # 这里需要从数据库查询相同文档、相邻页面的块
    #     # 简化实现：在相同文档中查找相近块
    #     context_filter = {
    #         "doc_id": doc_id
    #     }
        
    #     # 获取上下文块
    #     context_blocks = self.vector_indexer.collection.get(
    #         where=context_filter,
    #         limit=20
    #     )
        
    #     # 按位置排序
    #     if context_blocks and "ids" in context_blocks:
    #         # 构建上下文
    #         context_texts = []
    #         for i, block_id in enumerate(context_blocks["ids"]):
    #             if block_id != result["id"]:  # 排除自身
    #                 content = context_blocks["documents"][i]
    #                 context_texts.append(content)
            
    #         result["context"] = "\n".join(context_texts[:5])  # 最多5个上下文块
        
    #     return result

    def _add_context_blocks(self, result: Dict, context_size: int = 2) -> Dict:
        """
        为检索结果添加上下文（前后相邻的文本块）
        """
        metadata = result["metadata"]
        block_id = result["id"]
        doc_id = metadata.get("doc_id", "")

        # 第一步：从解析出序号
        current_seq = 0
        try:
            # 从 block_id 提取数字
            current_seq = metadata.get("seq", "")
        except:
            # 如果解析失败，直接返回原结果
            return result

        # 第二步：要找的相邻序号（前后各2个）
        target_seqs = [
            current_seq - 2,
            current_seq - 1,
            current_seq,
            current_seq + 1,
            current_seq + 2
        ]

        # 生成需要查询的 block_id 列表
        target_seq_ids = []
        for seq in target_seqs:
            target_seq_ids.append(seq)  # 保持 6 位数字


        # 第三步：从向量库批量获取这些块
        try:
            context_blocks = self.vector_indexer.collection.get(
                where={
                    "doc_id": doc_id,
                    "seq": {"$in": target_seq_ids}  # 精确查询相邻块
                }
            )
        except:
            return result

        # 第四步：按顺序排序上下文
        context_map = {}
        if context_blocks and "seq" in context_blocks:
            for i, seq in enumerate(context_blocks["seq"]):
                context_map[seq] = context_blocks["documents"][i]

        # 按正确顺序排列
        sorted_context = []
        for seq in target_seq_ids:
            if seq in context_map:
                    sorted_context.append(context_map[seq])

        # 第五步：存入 context 字段
        result["context"] = "\n".join(sorted_context)

        return result    