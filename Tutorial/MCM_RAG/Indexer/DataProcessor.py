from abc import ABC, abstractmethod
from typing import List
from langchain.docstore.document import Document
import re
from langchain_community.document_loaders import (
    PyPDFLoader, 
    PDFPlumberLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader,
    CSVLoader,
    UnstructuredMarkdownLoader,
    UnstructuredXMLLoader,
    UnstructuredHTMLLoader,
)

from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.config.parser import ConfigParser
import torch
from pathlib import Path

class DataProcessor(ABC):
    """Base class for all data processors"""
    @abstractmethod
    def process(self, file_path: str) -> List[Document]:
        pass

class PdfProcessor(DataProcessor):
    def process(self, file_path: str) -> str:
        try:
            loader = PyPDFLoader(file_path)
            documents = [doc.page_content for doc in loader.load()]
            text = ''
            for document in documents:
                text += clean_text(document)
            return text
        except Exception as e:
            raise ValueError(f"PdfProcessor error: {e}")

class TxtProcessor(DataProcessor):
    def process(self, file_path: str=None, encoding='utf8') -> str:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                text = ''
                for line in f:
                    text += clean_text(line)
            return text
        except Exception as e:
            raise ValueError(f"TxtProcessor error: {e}")

class AutoProcessor(DataProcessor):
    def process(self, file_path):
        DOCUMENT_LOADER_MAPPING = {
            ".pdf": (PDFPlumberLoader, {}),
            ".txt": (TextLoader, {"encoding": "utf8"}),
            ".doc": (UnstructuredWordDocumentLoader, {}),
            ".docx": (UnstructuredWordDocumentLoader, {}),
            ".ppt": (UnstructuredPowerPointLoader, {}),
            ".pptx": (UnstructuredPowerPointLoader, {}),
            ".xlsx": (UnstructuredExcelLoader, {}),
            ".csv": (CSVLoader, {}),
            ".md": (UnstructuredMarkdownLoader, {}),
            ".xml": (UnstructuredXMLLoader, {}),
            ".html": (UnstructuredHTMLLoader, {}),
        }

        ext = Path(file_path).suffix.lower()
        loader_tuple = DOCUMENT_LOADER_MAPPING.get(ext) 

        if loader_tuple:
            processor_class, args = loader_tuple 
            processor = processor_class(file_path, **args) 
            documents = [doc.page_content for doc in processor.load()]
            text = ''
            for document in documents:
                text += clean_text(document)
            return text
        else:
            raise ValueError(f"no match processor error: {ext}")
            exit(0)

def clean_text(text: str) -> str:
    """
    文本清洗函数：
    1. 合并被换行断开的单词（如 xxx-\nxxx → xxxxxx）
    2. 将换行符转换为空格
    """
    # 第一步：处理连字符换行
    text = re.sub(r'-\n', '', text)
    
    # 第二步：处理普通换行
    text = re.sub(r'\n', ' ', text)
    
    return text.strip()


class MarkerProcessor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def process(self, file_path: str) -> str:
        print(f"   [Marker 1.0+] 启动标准解析路径: {file_path} ...")

        try:
            # 1. 1.0.0+ 正确的导入路径
            from marker.converters.pdf import PdfConverter
            from marker.models import create_model_dict
            from marker.output import text_from_rendered

            # 2. 预加载模型 (利用你的 4070 算力)
            model_dict = create_model_dict()

            # 3. 实例化转换器
            converter = PdfConverter(artifact_dict=model_dict)

            # 4. 执行转换
            # 如果这里还报 to_dict，说明是内部异常，我们捕获它
            rendered = converter(file_path)

            # 5. 👑 核心修复：1.0.0+ 提取文本的标准方式
            # text_from_rendered 是官方提供的“防弹”提取函数
            full_text, _, _ = text_from_rendered(rendered)

            return full_text if full_text else "解析结果为空"

        except Exception as e:
            # 如果还是报 to_dict，我们直接从报错对象里硬挤出数据
            print(f"   ⚠️ 解析中触发 Bug ({e})，启动紧急手动提取...")
            try:
                # 最后的保底：如果已经有了 rendered 变量且它是字典
                if 'rendered' in locals() and isinstance(rendered, dict):
                    return rendered.get("markdown", str(rendered))

                # 如果是 import 错误或其他，直接抛出，不再套娃
                raise e
            except NameError:
                print("   ❌ 引擎初始化阶段即崩溃，请检查环境。")
                raise e