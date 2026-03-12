import os
from typing import List
from langchain.docstore.document import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class BaseGenerator:
    def generate(self, query: str, retrieved_docs: List[Document]) -> str:
        raise NotImplementedError


class DeepseekAPIGenerator(BaseGenerator):
    def __init__(self, **kwargs):
        print("🚀 [Generator] 正在初始化 DeepSeek 生成器...")

        self.model_name = kwargs.get("model_name", "deepseek-chat")

        # ✅ 修复 3：确保 DeepSeek 的 base_url 带有 /v1 后缀，防止路由 404
        raw_api_base = kwargs.get("api_base", "https://api.deepseek.com")
        if "deepseek" in raw_api_base and not raw_api_base.endswith("/v1"):
            self.api_base = raw_api_base + "/v1"
        else:
            self.api_base = raw_api_base

        self.temperature = kwargs.get("temperature", 0.1)
        self.max_tokens = kwargs.get("max_tokens", 4096)

        # ✅ 修复 2：如果环境变量没取到，使用占位符，防止 Pydantic 校验直接崩溃
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("⚠️ 警告：未检测到 OPENAI_API_KEY，系统将使用虚拟 Key，真实提问时会报错！")
            api_key = "dummy_key_to_prevent_pydantic_crash"

        # ✅ 修复 1：使用最新的参数规范 base_url 和 api_key，消除弃用警告
        self.llm = ChatOpenAI(
            model=self.model_name,
            base_url=self.api_base,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # 学术严谨版 Prompt
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的学术论文分析助手。请严格基于以下【参考片段】回答用户的问题。

【参考片段】
{context}

【回答要求】
1. 回答要逻辑清晰、专业严谨，严格基于参考片段的内容进行归纳和推理。
2. 如果参考片段中包含具体的算法名称、模型结构、公式或数据，请务必在回答中准确保留。
3. 如果参考片段中没有足够的信息来回答该问题，请直接回答“根据提供的文献片段，无法得知此问题的准确答案”，绝不能凭空捏造（Hallucination）。
"""),
            ("human", "问题：{query}")
        ])
        print("✅ [Generator] 生成器就绪！")

    def generate(self, query: str, retrieved_docs: List[Document]) -> str:
        # 判空保护
        if not retrieved_docs:
            return "没有检索到任何相关文献片段，无法生成回答。"

        # 将文档列表拼接为上下文
        context_text = "\n\n---\n\n".join([
            f"片段 {i + 1}:\n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs)
        ])

        # 填充 Prompt
        messages = self.prompt_template.format_messages(
            context=context_text,
            query=query
        )

        print(f"🤖 [Generator] 正在向大模型发送请求并思考...")
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"❌ 调用大模型 API 失败，请检查网络或 API Key。错误详情：{e}"


# 工厂模式映射表
GENERATOR_MAPPING = {
    "DeepseekAPIGenerator": DeepseekAPIGenerator,
}


class Generator:
    """生成器的工厂包装类"""

    def __init__(self, config: dict):
        self.config = config

        gen_cfg = self.config.get("generator", {})
        gen_type = gen_cfg.get("type", "DeepseekAPIGenerator")
        params = gen_cfg.get("params", {})

        gen_class = GENERATOR_MAPPING.get(gen_type)
        if gen_class is None:
            raise ValueError(f"Unknown generator type: {gen_type}")

        self.Generator = gen_class(**params)