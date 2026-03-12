import os
import sys
import json
import warnings
import pandas as pd

# 1. 🛡️ 强行注入环境变量
os.environ["OPENAI_API_KEY"] = ""
os.environ["OPENAI_API_BASE"] = ""
os.environ["JUDGE_API_KEY"] = ""
os.environ["JUDGE_API_BASE"] = ""
# 屏蔽警告
warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# 导入 Ragas 套件
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper  # 🌟 新增：Embedding 包装器
from ragas.run_config import RunConfig  # 🌟 新增：并发控制器

from langchain_openai import ChatOpenAI

# 导入你的解耦引擎
from Tutorial.MCM_RAG.Indexer.Indexer import Indexer
from Tutorial.MCM_RAG.Retriever.Retriever import Retriever
from Tutorial.MCM_RAG.Generator.Generator import Generator

CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config_new_1.json")


def run_evaluation():
    print("=" * 60)
    print("⚖️ Ragas 0.2.0 大厂级自动评估流水线 (挂载 RTX 4070)")
    print("=" * 60)

    # ---------------------------------------------------------
    # 第一阶段：静默启动 RAG
    # ---------------------------------------------------------
    print("\n[系统启动] 正在加载配置文件并注入环境变量...")
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    if "generator" in config and "params" in config["generator"]:
        config["generator"]["params"]["api_base"] = os.environ["OPENAI_API_BASE"]

    indexer = Indexer(config)
    parent_retriever = indexer.retriever
    retriever_manager = Retriever(parent_retriever, config)
    generator_manager = Generator(config)

    print("✅ 你的底层 RAG 引擎已成功挂载！")

    # ---------------------------------------------------------
    # 第二阶段：配置 Ragas 裁判
    # ---------------------------------------------------------
    # ⚠️ 强烈建议：裁判模型使用 deepseek-chat，避免 R1 的 <think> 标签搞崩 Ragas 的 JSON 解析
    raw_llm = ChatOpenAI(
        model="deepseek-chat",  # 🌟 修复：换用标准大模型

        base_url=os.environ["JUDGE_API_BASE"],
        api_key=os.environ["JUDGE_API_KEY"],
        temperature=0,
        max_retries=3, # 增加网络重试机制
        n = 1

    )
    judge_llm = LangchainLLMWrapper(raw_llm)

    # 🌟 修复核心：从你的 Indexer 中直接提取跑在 4070 上的 BGE-M3 作为 Embedding 裁判！
    judge_embeddings = LangchainEmbeddingsWrapper(indexer.embeddings_model)

    # 在 0.2.0 版本中，实例化 Metric 时不需要再手动塞入 llm，直接在全局 evaluate 里注入即可
    metrics_to_run = [
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),

    ]

    # ---------------------------------------------------------
    # 第三阶段：执行测试
    # ---------------------------------------------------------
    test_json_path = os.path.join(PROJECT_ROOT, "test_config", "test_dataset.json")
    with open(test_json_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    samples = []
    for item in test_data:
        q = item["question"]
        print(f"\n🙋 正在拷问系统: {q}")

        retrieved_docs = retriever_manager.Retriever.retrieval(q)
        print(f"   [Debug] 检索到 {len(retrieved_docs)} 条片段")

        answer_text = generator_manager.Generator.generate(q, retrieved_docs)
        print(f"🤖 系统回答预览: {answer_text[:60]}...")

        contexts = [doc.page_content for doc in retrieved_docs]
        sample = SingleTurnSample(
            user_input=q,
            response=answer_text,
            retrieved_contexts=contexts,
            reference=item["ground_truth"]  # 注意：在 0.2.0 中这个字段叫 reference 而不是 ground_truth
        )
        samples.append(sample)

    # ---------------------------------------------------------
    # 第四阶段：提交裁判
    # ---------------------------------------------------------
    print("\n⚖️ 资料收集完毕，开始进行 Ragas 自动化打分...")
    eval_dataset = EvaluationDataset(samples)

    # 🌟 修复核心：全局注入 Judge 参数，并限制最大并发数为 2，防止 API 被限流
    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics_to_run,
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=RunConfig(max_workers=2)
    )

    print("\n🏆 评估完成！最终得分：")
    print(result)

    report_path = os.path.join(PROJECT_ROOT, "rag_evaluation_report.csv")
    result.to_pandas().to_csv(report_path, index=False, encoding='utf-8-sig')
    print(f"📁 详细报告已存至: {report_path}")


if __name__ == "__main__":
    run_evaluation()