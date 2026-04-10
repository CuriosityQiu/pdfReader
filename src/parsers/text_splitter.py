from typing import List
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .pdf_parser import DocumentBlock


# 先使用 merge_related_blocks 方法对小块进行合并，
# 再对合并后的所有块使用 split_document_blocks 进行切割即可
class SemanticTextSplitter:
    """语义感知的文本分割器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
        )
        
    def split_document_blocks(self, blocks: List[DocumentBlock]) -> List[DocumentBlock]:
        """对文档块进行进一步分割"""
        split_blocks = []
        
        for block in blocks:
            # 遍历所有块，但只处理文本块
            if block.type != "text":
                split_blocks.append(block)
                continue
                
            # 对长文本块进行分割
            if len(block.content) > 300:  # 超过300字符才分割
                chunks = self.splitter.split_text(block.content)
                
                for i, chunk in enumerate(chunks):
                    chunk_id = f"{block.id}_chunk{i}"
                    # 创建子块，继承父块元数据
                    split_blocks.append(DocumentBlock(
                        id=chunk_id,
                        type=block.type,
                        page_num=block.page_num,
                        content=chunk,
                        bbox=block.bbox,  # 近似坐标
                        metadata={
                            **block.metadata,   # 继承父块所有元数据
                            "parent_block": block.id,
                            "chunk_index": i,
                            "total_chunks": len(chunks)
                        }
                    ))
            else:
                split_blocks.append(block)
        
        return split_blocks
    
    def merge_related_blocks(self, blocks: List[DocumentBlock], max_gap: int = 2, max_merge_size: int = 300) -> List[DocumentBlock]:
        """ 合并相关的短块（解决跨页问题）
            max_gap最多允许跨两页合并
            把短的、位置近的、页码近的块合并在一起
        """
        if not blocks:
            return []
            
        # 先按页码，再按块在页面中的上下位置顺序进行排序
        sorted_blocks = sorted(blocks, key=lambda x: (x.page_num, x.bbox[1]))
        
        merged = []             # 合并完成后的块
        current_group = []      # 当前正在合并的一组块
        current_length = 0
        for block in sorted_blocks:
            # 当前块的长度
            block_length = len(block.content)

            if not current_group:
                current_group.append(block)
                current_length += block_length
            else:
                last_block = current_group[-1]
                
                # 判断是否应该合并
                should_merge = (
                    block.page_num == last_block.page_num or
                    block.page_num - last_block.page_num <= max_gap
                    )and len(block.content) < 100 and (current_length + len(block.content)) < max_merge_size
                
                if should_merge:
                    current_group.append(block)
                else:
                    merged.append(self._merge_group(current_group))
                    current_group = [block]
                    current_length = len(block.content)
        
        if current_group:
            merged.append(self._merge_group(current_group))
            
        return merged
    
    def _merge_group(self, group: List[DocumentBlock]) -> DocumentBlock:
        """合并一组块"""
        if len(group) == 1:
            return group[0]
            
        first = group[0]
        last = group[-1]
        
        merged_content = " ".join([b.content for b in group])
        merged_bbox = (
            min(b.bbox[0] for b in group),
            min(b.bbox[1] for b in group),
            max(b.bbox[2] for b in group),
            max(b.bbox[3] for b in group)
        )
        
        return DocumentBlock(
            id=f"{first.id}_merged{len(group)}",
            type=first.type,
            page_num=first.page_num,
            content=merged_content,
            bbox=merged_bbox,
            metadata={
                **first.metadata,
                "merged_from": [b.id for b in group],
                "start_page": first.page_num,
                "end_page": last.page_num
            }
        )