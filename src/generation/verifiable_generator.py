from openai import OpenAI
from typing import List, Dict, Any
import re

class VerifiableGenerator:
    """支持引用的生成器"""
    
    def __init__(self, model_name: str = None, api_key: str = None, base_url: str = None):
        self.model_name = model_name
        self.client = None
        if api_key:
            try:
                self.client = OpenAI(api_key=api_key, base_url=base_url)
                print("生成器OpenAI客户端初始化成功")
            except Exception as e:
                print(f"生成器OpenAI客户端初始化失败: {e}")
        else:
            print("未提供有效的OpenAI API密钥，生成功能将被禁用")
            
    def generate_answer(self, query: str, evidence: List[Dict], 
                       max_tokens: int = 1000) -> Dict:
        """生成带引用的答案"""
        # 如果没有初始化client
        if not self.client:
            return {
                "answer": "无法生成答案：未配置有效的OpenAI API密钥",
                "citations": [],
                "raw_response": "API密钥无效",
                "evidence_used": []
            }
            
        # 1. 构建提示
        prompt = self._build_prompt(query, evidence)
        
        # 2. 调用大模型
        response = self._call_llm(prompt, max_tokens)
        
        # 3. 提取引用
        citations = self._extract_citations(response)
        
        # 4. 验证引用
        validated_citations = self._validate_citations(citations, evidence)
        
        return {
            "answer": self._clean_response(response),
            "citations": validated_citations,
            "raw_response": response,
            "evidence_used": [c["block_id"] for c in validated_citations]
        }
    
    def _build_prompt(self, query: str, evidence: List[Dict]) -> str:
        """构建提示词"""
        evidence_text = ""
        
        for i, ev in enumerate(evidence):
            content = ev.get("content", "")[:500]  # 截断避免过长
            metadata = ev.get("metadata", {})
            page_num = metadata.get("page_num", "N/A")
            block_id = ev.get("id", "")
            
            evidence_text += f"[证据{i+1} - 页码{page_num} - 块{block_id}]:\n{content}\n\n"
        
        prompt = f"""基于以下证据回答问题。请确保：
1. 回答必须准确基于提供的证据
2. 每陈述一个事实，必须用[页码-块ID]格式标注引用
3. 如果没有足够证据，请说明"证据不足"
4. 如果证据矛盾，请指出并说明

证据列表：
{evidence_text}

问题：{query}

请先思考证据是否充分，然后给出回答。
回答格式：
[页码-块ID] 回答内容...

答案："""
        
        return prompt
    
    def _call_llm(self, prompt: str, max_tokens: int) -> str:
        """调用大模型"""
        if not self.client:
            return "错误：未配置有效的OpenAI API密钥，无法生成答案。"
            
        try:
            # 使用OpenAI API
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "你是一个严谨的AI助手，只基于提供的证据回答问题。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            # 如果无法使用API，使用备用方案
            return self._fallback_generation(prompt)
    
    def _extract_citations(self, response: str) -> List[Dict]:
        """从回答中提取引用"""
        citations = []
        
        # 匹配 [页码数字-块ID] 格式
        citation_pattern1 = r'\[页码(\d+)-块([^\]]+)\]'
        for match in re.finditer(citation_pattern1, response):
            page_num = match.group(1)
            block_id = match.group(2)
            
            citations.append({
                "page_num": int(page_num),
                "block_id": block_id,
                "text": response[match.start():match.end()],
                "position": match.start()
            })
        
        # 如果没有找到，尝试旧格式 [数字-字符串]
        if not citations:
            citation_pattern2 = r'\[(\d+)-([^\]]+)\]'
            for match in re.finditer(citation_pattern2, response):
                page_num = match.group(1)
                block_id = match.group(2)
                
                citations.append({
                    "page_num": int(page_num),
                    "block_id": block_id,
                    "text": response[match.start():match.end()],
                    "position": match.start()
                })
        
        return citations
    
    def _validate_citations(self, citations: List[Dict], evidence: List[Dict]) -> List[Dict]:
        """验证引用是否有效"""
        valid_citations = []
        
        # 创建证据映射
        evidence_map = {ev["id"]: ev for ev in evidence}
        
        for citation in citations:
            block_id = citation["block_id"]
            
            # 检查block_id是否存在
            if block_id in evidence_map:
                # 验证页码是否匹配
                ev_metadata = evidence_map[block_id].get("metadata", {})
                ev_page = ev_metadata.get("page_num")
                
                if ev_page == citation["page_num"]:
                    citation["valid"] = True
                    citation["evidence_content"] = evidence_map[block_id]["content"]
                else:
                    citation["valid"] = False
                    citation["error"] = f"页码不匹配: 引用{ev_page} vs 证据{citation['page_num']}"
            else:
                citation["valid"] = False
                citation["error"] = f"块ID不存在: {block_id}"
            
            valid_citations.append(citation)
        
        return valid_citations
    
    def _clean_response(self, response: str) -> str:
        """清理回答（移除思考过程等）"""
        # 移除可能的"思考："部分
        lines = response.split('\n')
        cleaned_lines = []
        
        for line in lines:
            if line.startswith('思考:') or line.startswith('思考：'):
                continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _fallback_generation(self, prompt: str) -> str:
        """备用生成方案"""
        
        return "基于现有证据，我暂时无法提供准确的回答。"