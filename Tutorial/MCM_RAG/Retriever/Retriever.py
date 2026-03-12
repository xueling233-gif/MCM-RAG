from typing import List
from langchain.docstore.document import Document

# 混合检索与重排序相关的 LangChain 组件
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder


class CosinRetriever:
    def __init__(self, parent_retriever, **kwargs):
        self.retriever = parent_retriever
        self.top_k = kwargs.get("top_k", 5)

    def retrieval(self, query: str) -> List[Document]:
        # invoke 是 LangChain 新版推荐的调用方式
        return self.retriever.invoke(query)[:self.top_k]


class HybridRerankRetriever:
    # ✅ 修复 1：统一使用 **kwargs 接收参数，与 CosinRetriever 保持完美一致
    def __init__(self, parent_retriever, **kwargs):
        print("🚀 [Retriever] 正在初始化混合检索器...")
        self.dense_retriever = parent_retriever

        print("   -> 正在提取数据构建 BM25 词频索引...")
        vector_data = parent_retriever.vectorstore.get()

        docs_for_bm25 = []
        # ✅ 修复 2：增加安全校验，防止首次启动时数据库为空导致 KeyError 崩溃
        if vector_data and vector_data.get('documents'):
            for txt, meta in zip(vector_data['documents'], vector_data['metadatas']):
                docs_for_bm25.append(Document(page_content=txt, metadata=meta))
        else:
            print("   ⚠️ 向量库暂无数据，使用空文档初始化 BM25。")
            docs_for_bm25 = [Document(page_content="empty init document", metadata={"source": "none"})]

        self.bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
        self.bm25_retriever.k = 10

        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.dense_retriever],
            weights=[0.4, 0.6]
        )

        print("🚀 [Retriever] 正在加载 BGE-Reranker-v2 模型到显存...")
        # 从 kwargs 获取配置
        rerank_model_name = kwargs.get("rerank_model", "BAAI/bge-reranker-v2-m3")
        top_k = kwargs.get("top_k", 5)

        # 确保跑在你的 4070 上
        model = HuggingFaceCrossEncoder(
            model_name=rerank_model_name,
            model_kwargs={'device': 'cuda'}
        )
        compressor = CrossEncoderReranker(model=model, top_n=top_k)

        self.final_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=self.ensemble_retriever
        )
        print("✅ [Retriever] 混合检索与重排序器初始化完成！")

    def retrieval(self, query: str) -> List[Document]:
        return self.final_retriever.invoke(query)


# 工厂模式映射表
RETRIEVER_MAPPING = {
    "CosinRetriever": CosinRetriever,
    "HybridRerankRetriever": HybridRerankRetriever
}


class Retriever:
    """
    检索器的工厂包装类
    """

    def __init__(self, parent_retriever, config: dict):
        self.config = config

        retriever_cfg = self.config.get("retriever", {})
        # 默认使用我们刚写的高级检索器
        retriever_type = retriever_cfg.get("type", "HybridRerankRetriever")
        params = retriever_cfg.get("params", {})

        retriever_class = RETRIEVER_MAPPING.get(retriever_type)
        if retriever_class is None:
            raise ValueError(f"Unknown retriever type: {retriever_type}")

        # ✅ 修复 3：统一解包传参 (**params)，完美兼容所有 Retriever
        self.Retriever = retriever_class(parent_retriever, **params)