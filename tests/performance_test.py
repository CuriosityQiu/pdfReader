import time
import statistics
from src.system.main_system import MultiModalRAGSystem

def run_performance_test(pdf_path: str, num_queries: int = 10):
    """运行性能测试"""
    system = MultiModalRAGSystem()
    system.initialize()
    
    # 1. 索引性能测试
    print("1. 索引性能测试")
    start_time = time.time()
    index_result = system.index_document(pdf_path)
    index_time = time.time() - start_time
    
    print(f"   文档页数: 约{index_result.get('block_count', 0)//10}页")
    print(f"   索引时间: {index_time:.2f}秒")
    print(f"   块数/秒: {index_result.get('block_count', 0)/index_time:.1f}")
    
    # 2. 查询性能测试
    print("\n2. 查询性能测试")
    
    test_queries = [
        "文档的主要内容是什么？",
        "有哪些关键信息？",
        "请总结文档",
        "文档的结论是什么？",
        "作者的主要观点是什么？"
    ]
    
    retrieval_times = []
    generation_times = []
    accuracies = []
    
    for query in test_queries[:num_queries]:
        # 检索时间
        start = time.time()
        evidence = system.retriever.retrieve(query, top_k=10)
        retrieval_time = time.time() - start
        retrieval_times.append(retrieval_time)
        
        # 生成时间
        start = time.time()
        result = system.generator.generate_answer(query, evidence)
        generation_time = time.time() - start
        generation_times.append(generation_time)
        
        # 准确率
        accuracy = result.get("metrics", {}).get("citation_accuracy", 0)
        accuracies.append(accuracy)
        
        print(f"   查询: {query[:30]}...")
        print(f"     检索: {retrieval_time:.3f}s, 生成: {generation_time:.3f}s, 准确率: {accuracy:.1%}")
    
    # 统计结果
    print("\n3. 性能统计")
    print(f"   平均检索时间: {statistics.mean(retrieval_times):.3f}s")
    print(f"   平均生成时间: {statistics.mean(generation_times):.3f}s")
    print(f"   平均引用准确率: {statistics.mean(accuracies):.1%}")
    print(f"   总查询时间(10次): {sum(retrieval_times)+sum(generation_times):.2f}s")
    
    return {
        "index_time": index_time,
        "avg_retrieval_time": statistics.mean(retrieval_times),
        "avg_generation_time": statistics.mean(generation_times),
        "avg_accuracy": statistics.mean(accuracies)
    }

if __name__ == "__main__":
    # 测试样本PDF路径
    test_pdf = "samples/test_document.pdf"
    run_performance_test(test_pdf)