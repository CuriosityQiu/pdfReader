import argparse
import sys
from src.system.main_system import MultiModalRAGSystem

def main():
    parser = argparse.ArgumentParser(description="多模态RAG系统")
    parser.add_argument("--mode", choices=["index", "query", "interactive"], 
                       default="interactive", help="运行模式")
    parser.add_argument("--input", type=str, help="输入PDF文件路径")
    parser.add_argument("--query", type=str, help="查询问题")
    parser.add_argument("--config", type=str, default="config/settings.yaml", 
                       help="配置文件路径")
    
    args = parser.parse_args()
    
    # 初始化系统
    system = MultiModalRAGSystem(args.config)
    system.initialize()
    
    if args.mode == "index":
        if not args.input:
            print("错误: 索引模式需要指定 --input 参数")
            sys.exit(1)
        
        result = system.index_document(args.input)
        print(f"文档索引完成: {result}")
        
    elif args.mode == "query":
        if not args.query:
            print("错误: 查询模式需要指定 --query 参数")
            sys.exit(1)
        
        result = system.query(args.query)
        
        print("\n" + "="*50)
        print(f"问题: {args.query}")
        print("="*50)
        print(f"答案: {result['answer']}")
        print("\n引用:")
        for citation in result.get("citations", []):
            status = "✓" if citation.get("valid") else "✗"
            print(f"  {status} [{citation['page_num']}-{citation['block_id']}]")
        print(f"\n准确率: {result['metrics']['citation_accuracy']:.2%}")
        
    elif args.mode == "interactive":
        print("多模态RAG系统 - 交互模式")
        print("命令: index <pdf路径> | query <问题> | info | exit")
        
        while True:
            try:
                user_input = input("\n> ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() == "exit":
                    break
                    
                elif user_input.lower() == "info":
                    info = system.get_document_info()
                    print(f"已加载文档: {info.get('loaded_documents', 0)}")
                    for doc_id, doc_info in info.get("documents", {}).items():
                        print(f"  - {doc_id}: {doc_info.get('path', '')}")
                
                elif user_input.startswith("index "):
                    pdf_path = user_input[6:].strip()
                    result = system.index_document(pdf_path)
                    print(f"索引结果: {result}")
                
                elif user_input.startswith("query "):
                    question = user_input[6:].strip()
                    result = system.query(question)
                    
                    print("\n" + "="*50)
                    print(f"问题: {question}")
                    print("="*50)
                    print(f"答案: {result['answer']}")
                    
                    if result.get("citations"):
                        print("\n引用验证:")
                        for citation in result["citations"]:
                            status = "有效" if citation.get("valid") else "无效"
                            print(f"  [{citation['page_num']}-{citation['block_id']}]: {status}")
                    
                    print(f"\n检索到 {result['metrics']['total_evidence']} 条证据")
                    print(f"引用准确率: {result['metrics']['citation_accuracy']:.2%}")
                
                else:
                    print("未知命令，可用命令: index <路径>, query <问题>, info, exit")
                    
            except KeyboardInterrupt:
                print("\n退出系统")
                break
            except Exception as e:
                print(f"错误: {e}")

if __name__ == "__main__":
    main()