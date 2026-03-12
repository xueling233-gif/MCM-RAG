import os
import glob
import json
from pathlib import Path
from typing import List

# LangChain 相关核心组件
from langchain_chroma import Chroma
from langchain.storage import LocalFileStore
from langchain.storage.encoder_backed import EncoderBackedStore
from langchain.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings

# 本地数据处理模块 (保留 Marker 解析支持)
from .DataProcessor import PdfProcessor, TxtProcessor, MarkerProcessor

# 仅保留文档加载器的映射，彻底废弃旧的 Chunker 和 Embedder 映射
DOCUMENT_LOADER_MAPPING = {
    ".pdf": (MarkerProcessor, {}),  # ✅ 使用支持公式和排版的高级 Marker 解析
    ".txt": (TxtProcessor, {"encoding": "utf8"}),
}


class Indexer:
    def __init__(self, config: dict):
        self.config = config
        self.vectorstore = None
        self.docstore = None
        self.retriever = None  # 把终极检索器提升为类的全局属性

        self._init_components()

    def _init_components(self):
        print("🚀 [Indexer] 正在初始化底层的 embeddings 模型 (BGE-M3)...")
        # 1. 初始化底层的 embeddings 模型 (BGE-M3，强制使用 CUDA 跑在 4070 上)
        embedder_cfg = self.config.get("embedder", {})
        model_name = embedder_cfg.get("params", {}).get("model_name", "BAAI/bge-m3")

        self.embeddings_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cuda'},
            encode_kwargs={'normalize_embeddings': True}
        )

        # 2. 初始化 Chroma 向量库 (持久化存储子块的稠密向量)
        self.vectorstore = Chroma(
            collection_name="mcm_papers",
            embedding_function=self.embeddings_model,
            persist_directory="./chroma_db_advanced"
        )

        # 3. 初始化硬盘持久化存储 (用于存储完整的父文档原文)
        fs = LocalFileStore("./docstore_advanced")

        # 定义序列化和反序列化方法 (把 Document 对象变成能在硬盘读写的字节流)
        def _doc_to_bytes(doc: Document) -> bytes:
            return json.dumps(doc.dict()).encode("utf-8")

        def _bytes_to_doc(b: bytes) -> Document:
            return Document(**json.loads(b.decode("utf-8")))

        # 构建支持硬盘读写的 docstore
        self.docstore = EncoderBackedStore(
            store=fs,
            key_encoder=lambda x: x,
            value_serializer=_doc_to_bytes,
            value_deserializer=_bytes_to_doc
        )

        # 4. 全局初始化 ParentDocumentRetriever (解决语义断裂的核心架构)
        child_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
        parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

        self.retriever = ParentDocumentRetriever(
            vectorstore=self.vectorstore,
            docstore=self.docstore,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
        )

    def _get_data_processor(self, file_path: str) -> str:
        # 自动根据文件后缀加载对应的处理器 (如 PDF 会调用 MarkerProcessor)
        ext = Path(file_path).suffix.lower()
        loader_mapping = DOCUMENT_LOADER_MAPPING.get(ext)
        if loader_mapping is None:
            raise ValueError(f"Indexer_get_data_processor error: 不支持的文件类型 {ext}")
        processor, loader_args = loader_mapping
        return processor(**loader_args).process(file_path)

    def index(self, source_path: str):
        """
        升级版 index：自动判断是单文件还是文件夹，支持批量解析与增量入库
        """
        all_docs = []

        # 1. 判断传入的是文件夹还是单个文件
        if os.path.isdir(source_path):
            print(f"📂 [Indexer] 检测到文件夹，准备批量解析: {source_path}")
            pdf_files = glob.glob(os.path.join(source_path, "**/*.pdf"), recursive=True)
            files_to_process = pdf_files
        else:
            print(f"📄 [Indexer] 准备解析单文件: {source_path}")
            files_to_process = [source_path]

        # 2. 遍历解析所有文件
        for file_path in files_to_process:
            try:
                print(f"   -> 正在使用 Marker 解析: {file_path}")
                text = self._get_data_processor(file_path)
                doc = Document(page_content=text, metadata={"source": file_path})
                all_docs.append(doc)
            except Exception as e:
                print(f"   ❌ 解析 {file_path} 失败: {e}")
                continue  # 哪怕有一篇报错，跳过继续解析下一篇

        if not all_docs:
            print("⚠️ [Indexer] 没有解析到任何有效文档！")
            return self.retriever

        # 3. 批量入库 (BGE-M3 会在 4070 上火力全开)
        print(f"📦 [Indexer] 正在将 {len(all_docs)} 篇文档进行父子分块并存入本地数据库...")
        self.retriever.add_documents(all_docs)

        print(f"✅ [Indexer] 批量索引完成！所有数据已持久化。")

        # 返回全局检索器，供下游 Retriever 模块使用
        return self.retriever