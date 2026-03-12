import os
import sys
import json
import warnings

# ================= 🛡️ 核心防坑：绝对路径装甲 =================
# 获取当前 main_advanced.py 所在的绝对路径 (项目根目录)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# 强行把项目根目录塞进 Python 的查找路径中，彻底杜绝 ModuleNotFoundError
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# 忽略烦人的底层模型警告日志
warnings.filterwarnings("ignore")
# =========================================================

# 现在导包绝对不会报错了
from Tutorial.MCM_RAG.Indexer.Indexer import Indexer
from Tutorial.MCM_RAG.Retriever.Retriever import Retriever
from Tutorial.MCM_RAG.Generator.Generator import Generator

# ================= 配置区 =================
# 1. 设置你的专属代理 API KEY (填入你之前用的 sk-bMBkl... 完整版)
os.environ["OPENAI_API_KEY"] = ""

# 2. 锁定配置文件的绝对路径，杜绝 FileNotFoundError
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config_new_1.json")


# =========================================

def main():
    print("=" * 60)
    print("🎓 MCM-Insight 学术论文分析系统 (RTX 4070 加速版)")
    print("=" * 60)

    # 1. 读取配置文件
    if not os.path.exists(CONFIG_PATH):
        print(f"❌ 致命错误：找不到配置文件 {CONFIG_PATH}")
        print("请确保在项目根目录下存在 config/config_new_1.json 文件！")
        return

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 2. 启动底层系统 (连接双库)
    print("\n[系统初始化] 正在连接本地知识库与模型权重...")
    indexer = Indexer(config)

    # 3. 交互式数据录入
    user_choice = input("\n👉 是否需要解析录入新的 PDF 论文？(y/n) [默认 n]: ").strip().lower()
    if user_choice == 'y':
        file_path = input("📂 请输入 PDF 文件或文件夹的绝对路径 (例如 dataset/): ").strip()
        # 优化路径判断
        abs_file_path = file_path if os.path.isabs(file_path) else os.path.join(PROJECT_ROOT, file_path)

        if os.path.exists(abs_file_path):
            parent_retriever = indexer.index(abs_file_path)
        else:
            print(f"❌ 路径 {abs_file_path} 不存在，使用已有知识库启动。")
            parent_retriever = indexer.retriever
    else:
        print("⏭️ 跳过录入，直接加载已有知识库。")
        parent_retriever = indexer.retriever

    # 4. 初始化上层系统
    print("\n[系统初始化] 正在构建混合检索器 (BM25 + BGE-Rerank)...")
    retriever_manager = Retriever(parent_retriever, config)

    print("[系统初始化] 正在连接 DeepSeek 大模型中心...")
    generator_manager = Generator(config)

    print("\n" + "=" * 60)
    print("✅ 系统全部就绪！您可以开始针对美赛论文进行提问了。(输入 'q' 退出)")
    print("=" * 60)

    # 5. 持续问答循环
    while True:
        query = input("\n🙋 你的问题: ").strip()
        if query.lower() in ['q', 'quit', 'exit']:
            print("👋 感谢使用，再见！")
            break
        if not query:
            continue

        try:
            # 执行混合检索
            print(f"🔍 正在深入检索相关文献片段...")
            retrieved_docs = retriever_manager.Retriever.retrieval(query)

            if not retrieved_docs:
                print("⚠️ 未检索到相关文献片段，请尝试更换关键词。")
                continue

            print(f"📚 成功召回 {len(retrieved_docs)} 个关键片段，正在交由大模型思考...")

            # 执行最终生成
            answer = generator_manager.Generator.generate(query, retrieved_docs)

            # 打印排版后的回答
            print("\n" + "-" * 40 + " 🤖 回答 " + "-" * 40)
            print(answer)
            print("-" * 88)

            # 打印溯源信息 (展示 RAG 的可信度)
            print("🔗 参考来源:")
            for i, doc in enumerate(retrieved_docs):
                source = doc.metadata.get('source', 'Unknown Document')
                # 提取前 40 个字符作为预览，去除换行符让排版更美观
                preview = doc.page_content[:40].replace('\n', ' ')
                print(f"  [{i + 1}] {source} | 摘要: {preview}...")

        except Exception as e:
            print(f"\n❌ 运行过程中发生未捕获异常: {e}")


if __name__ == "__main__":
    main()