import fitz  # PyMuPDF
import pdfplumber
from typing import List, Dict, Any
from dataclasses import dataclass
import hashlib

@dataclass
class DocumentBlock:
    """文档块基类"""
    id: str                     # 唯一ID
    type: str                   # "text", "table", "image", "title"
    page_num: int               # 页码
    content: str                # 内容
    bbox: tuple                 # (x0, y0, x1, y1) 归一化坐标
    metadata: Dict[str, Any]    # 额外内容(字体、页码等)
    
class PDFParser:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        # 根据文件路径生成8位ID
        self.doc_id = hashlib.md5(pdf_path.encode()).hexdigest()[:8]
        
    def parse(self) -> List[DocumentBlock]:
        """解析PDF文档"""
        # 调用_parser_page函数解析PDF文档中的每一页
        with fitz.open(self.pdf_path) as pdf_doc:
            blocks = []
            
            for page_idx in range(len(pdf_doc)):
                page = pdf_doc[page_idx]
                page_blocks = self._parse_page(page, page_idx + 1)
                blocks.extend(page_blocks)
                
        return blocks
    
    def _parse_page(self, page, page_num: int) -> List[DocumentBlock]:
        """解析单个页面"""
        blocks = []
        
        # 1. 提取文本块
        text_blocks = self._extract_text_blocks(page, page_num)
        blocks.extend(text_blocks)
        
        # 2. 提取图片（目前未实现）
        image_blocks = self._extract_image_blocks(page, page_num)
        blocks.extend(image_blocks)
        
        # 3. 使用pdfplumber尝试提取表格
        with pdfplumber.open(self.pdf_path) as pdf:
            table_page = pdf.pages[page_num - 1]
            tables = table_page.find_tables()
            for i, table in enumerate(tables):
                table_block = self._create_table_block(table.extract(), page_num, i, table.bbox, page.rect)
                blocks.append(table_block)
                
        return blocks
    
    def _extract_text_blocks(self, page, page_num: int) -> List[DocumentBlock]:
        """提取文本块（支持语义分段）"""
        blocks = []
        
        # 使用PyMuPDF获取文本块
        text_instances = page.get_text("dict")
        
        for block_idx, block in enumerate(text_instances.get("blocks", [])):
            # 如果没有line就不是文本块，跳过
            if "lines" not in block:
                continue
                
            # 创建空字符串，将块内的文字拼在一起
            block_text = ""
            for line in block["lines"]:
                for span in line.get("spans", []):
                    block_text += span.get("text", "") + " "
            
            # 去掉文本前后的空格、换行符、制表符
            if block_text.strip():
                # 生成唯一块号ID = {doc_id} + _p{页号} + _b{块在当页的序号}
                block_id = f"{self.doc_id}_p{page_num}_b{block_idx}"
                
                # 计算归一化坐标bbox用于确定块在pdf页面中的位置
                bbox = block.get("bbox", (0, 0, 0, 0))
                norm_bbox = self._normalize_bbox(bbox, page.rect)
                
                # 添加处理好的块信息
                blocks.append(DocumentBlock(
                    id=block_id,
                    type="text",
                    page_num=page_num,
                    content=block_text.strip(),
                    bbox=norm_bbox,
                    # 附加信息字号、是否为标题
                    metadata={
                        "font_sizes": [s.get("size", 0) for s in block.get("spans", [])],
                        "is_title": self._is_title(block_text, block)
                    }
                ))
        
        return blocks
    
    def _extract_image_blocks(self, page, page_num: int) -> List[DocumentBlock]:
        """提取图片块（只记录位置）"""
        # image_list = page.get_images(full=True)
        blocks = []
        
        # for img_idx, img_info in enumerate(image_list):
        #     xref = img_info[0]
        #     base_image = self.pdf_doc.extract_image(xref)
            
        #     block_id = f"{self.doc_id}_p{page_num}_img{img_idx}"
            
        #     # 获取图片位置（需要从页面解析）
        #     blocks.append(DocumentBlock(
        #         id=block_id,
        #         type="image",
        #         page_num=page_num,
        #         content=f"图片_{img_idx}",  # 暂不解析内容
        #         bbox=(0, 0, 0, 0),  # 需要计算实际位置
        #         metadata={
        #             "image_size": base_image.get("image_size", (0, 0)),
        #             "colorspace": base_image.get("colorspace", 0)
        #         }
        #     ))
        
        return blocks
    
    def _create_table_block(self, table_data, page_num: int, table_idx: int, table_bbox, page_rect) -> DocumentBlock:
        """创建表格块"""
        table_text = "表格:\n"
        for row in table_data:
            table_text += " | ".join([str(cell) if cell else "" for cell in row]) + "\n"
        
        norm_bbox = self._normalize_bbox(table_bbox, page_rect)

        return DocumentBlock(
            # 使用doc_id + page_num + table_idx 用于唯一标识表块
            id=f"{self.doc_id}_p{page_num}_table{table_idx}",
            type="table",
            page_num=page_num,
            content=table_text.strip(),
            bbox=norm_bbox,  # 暂用占位符
            # 使用 metadata 记录行数和列数
            metadata={
                "rows": len(table_data),
                "cols": len(table_data[0]) if table_data else 0
            }
        )
    
    def _normalize_bbox(self, bbox, page_rect):
        """归一化坐标到[0,1]范围"""
        width = page_rect.width
        height = page_rect.height
        return (
            bbox[0] / width,
            bbox[1] / height,
            bbox[2] / width,
            bbox[3] / height
        )
    
    def _is_title(self, text: str, block: dict) -> bool:
        """标题判断规则"""
        # 1. 去掉空文本
        text = text.strip()
        if not text:
            return False

        # 2. 长度规则
        word_count = len(text.split())
        if word_count > 15:  # 标题不可能太长
            return False

        # 3. 获取最大字体
        max_font_size = 0
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                size = span.get("size", 0)
                if size > max_font_size:
                    max_font_size = size

        # 4. 根据最大字体和长度判断是否为标题
        if max_font_size >= 13 and word_count <= 12:
            return True

        # 5. 以数字、章节、第X章开头的也判定为标题
        if text.startswith(("第", "章", "第一节", "1.", "2.", "一、", "二、")):
            return True

        return False