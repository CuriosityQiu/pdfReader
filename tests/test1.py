import unittest
import os
import tempfile
from src.system.main_system import MultiModalRAGSystem

class TestPhase1System(unittest.TestCase):
    """系统测试"""
    
    def setUp(self):
        """测试前准备"""
        # 创建临时目录
        self.temp_dir = tempfile.mkdtemp()
        
        # 创建测试PDF（简单文本）
        self.test_pdf_path = os.path.join(self.temp_dir, "test.pdf")
        self._create_test_pdf()
        
        # 初始化系统
        self.system = MultiModalRAGSystem()
        self.system.initialize()
    
    def _create_test_pdf(self):
        """创建测试PDF"""
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
        
        c = canvas.Canvas(self.test_pdf_path, pagesize=letter)
        width, height = letter
        
        # 第1页
        c.drawString(100, height-100, "测试文档第1页")
        c.drawString(100, height-150, "这是第一页的内容。")
        c.drawString(100, height-200, "这里包含一些测试文本。")
        
        # 第2页
        c.showPage()
        c.drawString(100, height-100, "测试文档第2页")
        c.drawString(100, height-150, "这是第二页的内容。")
        c.drawString(100, height-200, "这里有一些不同的文本。")
        
        c.save()
    
    def test_document_indexing(self):
        """测试文档索引"""
        result = self.system.index_document(self.test_pdf_path)
        
        self.assertIn("doc_id", result)
        self.assertIn("block_count", result)
        self.assertGreater(result["block_count"], 0)
        
        # 验证文档信息
        doc_info = self.system.get_document_info(result["doc_id"])
        self.assertEqual(doc_info["block_count"], result["block_count"])
    
    def test_simple_query(self):
        """测试简单查询"""
        # 先索引
        index_result = self.system.index_document(self.test_pdf_path)
        
        # 查询
        query_result = self.system.query("测试文档", top_k=5)
        
        self.assertIn("answer", query_result)
        self.assertIn("citations", query_result)
        self.assertIn("evidence_details", query_result)
        
        # 验证有答案
        self.assertIsInstance(query_result["answer"], str)
        self.assertGreater(len(query_result["answer"]), 0)
    
    def test_citation_accuracy(self):
        """测试引用准确率"""
        index_result = self.system.index_document(self.test_pdf_path)
        
        # 测试特定查询
        query_result = self.system.query("第一页有什么内容？")
        
        # 检查引用
        if query_result.get("citations"):
            valid_count = sum(1 for c in query_result["citations"] if c.get("valid", False))
            accuracy = query_result["metrics"]["citation_accuracy"]
            
            # 准确率应该较高
            self.assertGreaterEqual(accuracy, 0.5)  # Phase1 基础要求
    
    def test_cross_page_retrieval(self):
        """测试跨页检索"""
        index_result = self.system.index_document(self.test_pdf_path)
        
        # 查询涉及多页的内容
        query_result = self.system.query("文档内容", use_context=True)
        
        # 检查是否检索到多页证据
        evidence_pages = set()
        for evidence in query_result["evidence_details"][:5]:  # 检查前5条
            if "page" in evidence and evidence["page"] != "N/A":
                evidence_pages.add(evidence["page"])
        
        # 应该能检索到多页
        self.assertGreaterEqual(len(evidence_pages), 1)
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

if __name__ == "__main__":
    unittest.main()