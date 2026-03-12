# 📚 MCM-RAG: 基于高阶检索架构的学术论文智能问答系统

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-Integration-green.svg)
![Ragas](https://img.shields.io/badge/Ragas-Evaluated-orange.svg)
![CUDA](https://img.shields.io/badge/CUDA-GPU_Accelerated-76B900.svg)

## 📖 项目背景与痛点解决

本项目是一个专门针对**数学建模竞赛（MCM）优秀论文**构建的本地化知识库问答系统（RAG）。
在真实的学术 PDF 文档处理中，传统的轻量级 RAG 方案往往面临以下致命痛点：
1. **公式与图表信息丢失**：传统的 PDF 提取工具（如 PyPDF）遇到复杂的 LaTeX 数学公式和表格时会产生严重的乱码。
2. **长文本语义断裂**：定长切块（Chunking）往往切碎了上下文，导致大模型生成答案时缺乏全局逻辑。
3. **低频专业术语召回率低**：纯粹的稠密向量检索（Dense Retrieval）对生僻的学术自创词汇（如“MHPM模型”、“Epstein-Peterson方法”）极其不敏感。

为此，本项目结合本地 **RTX 4070** GPU 算力，引入了 **版面感知解析、父子文档分块、混合检索与交叉重排** 等企业级高阶架构，彻底打通了复杂学术文档的 RAG 闭环。

---

## 🚀 核心架构与技术创新 (Core Architectures)

### 1. 版面感知解析 (Layout-aware Parsing)
弃用传统的纯文本提取器，引入了 **Marker** 视觉解析引擎。通过视觉语言模型（VLM）与排版分析，实现了复杂 PDF 向 Markdown 的高保真转换，完美还原 LaTeX 公式与多维表格。

### 2. 父子文档检索 (Parent-Document Retrieval)
构建了“双库联动”机制（ChromaDB + LocalFileStore）：
* **Child Chunk (子块, 200 tokens)**: 存入 Chroma 向量库，用于保障向量空间匹配的细粒度与极高精度。
* **Parent Chunk (父块, 1000 tokens)**: 存入本地硬盘，命中子块后自动回溯并召回完整的父级上下文，彻底解决长文本回答时的语义断裂问题。

### 3. 端云协同的混合检索与重排 (Hybrid Search & Cross-Encoder Reranking)
* **多路融合召回**: 手工构建 Hybrid Search 架构，利用本地数据动态构建 `BM25` (稀疏词频检索) 并结合 `BGE-M3` (稠密语义检索)，通过 **RRF (倒数秩融合算法)** 赋予专业术语更高的检索权重。
* **端侧 GPU 压缩重排**: 充分榨取本地显卡算力，在 CUDA 显存中挂载 `BAAI/bge-reranker-v2-m3` 模型。对初始召回的文档池进行深度 Self-Attention 交叉打分重排序，截断无效片段，大幅降低云端大模型的 API Token 成本（预估节省约 30%）。

---

## 📊 量化评估体系 (Ragas Evaluation)

本系统从零搭建了基于 `Ragas 0.2.0` 的自动化评估流水线（`evaluator.py`）。
使用极强逻辑推理能力的 `KAT-Coder-Exp-72B / DeepSeek` 作为裁判大模型，结合本地的 `BGE-M3` 作为裁判 Embedding 模型，在自建的 MCM 严苛测试集上取得了极佳的量化指标：

| 评估指标 (Metric) | 得分 (Score) | 业务含义 |
| :--- | :--- | :--- |
| **Context Recall** | `1.0000` | 检索器 100% 成功召回了回答标准答案所需的核心学术片段。 |
| **Context Precision** | `0.9907` | Cross-Encoder 重排效果极其显著，剔除了绝大部分噪音文档。 |
| **Faithfulness** | `0.7809` | 有效遏制了大模型的学术幻觉（当前及格，后续将通过 Prompt 持续优化）。|

---

## 💻 快速开始 (Quick Start)

### 1. 环境准备
```bash
git clone [https://github.com/你的用户名/你的仓库名.git](https://github.com/你的用户名/你的仓库名.git)
cd 你的仓库名

# 推荐使用 Conda 创建虚拟环境
conda create -n mcm_rag python=3.10
conda activate mcm_rag

# 安装依赖项 (含 LangChain, Marker, Ragas, Faiss, Chroma 等)
pip install -r requirements.txt
```
### 2. 配置环境变量
在项目根目录创建或修改 config/config_new_1.json 并配置相关参数。同时，在终端注入你的 API 密钥：
```bash
export OPENAI_API_KEY="your_api_key_here"
export OPENAI_API_BASE="[https://xxx](https://xxx)"
```
### 3. 运行项目
启动问答交互终端和评估流水线：
```bash
python Tutorial/NativeRag/main_advanced.py
python Tutorial/NativeRag/evaluator.py
```
## 📁 项目核心结构 (Project Structure)
```bash
📦 MCM-RAG
 ┣ 📂 Tutorial/NativeRag
 ┃ ┣ 📂 Indexer         # 数据解析与索引引擎 (Marker, Parent-Document)
 ┃ ┣ 📂 Retriever       # 混合检索与重排器 (BM25, BGE-M3, RRF, Cross-Encoder)
 ┃ ┣ 📂 Generator       # 大模型生成模块 (DeepSeek/KAT-Coder)
 ┃ ┣ 📜 app.py          # 基础应用入口
 ┃ ┣ 📜 main_advanced.py# 🚀 进阶版问答主程序 (混合检索完整链路)
 ┃ ┗ 📜 evaluator.py    # 📊 Ragas 自动化量化打分脚本
 ┣ 📂 config            # 配置文件目录
 ┣ 📂 test_config       # Ragas 测试集 (QA Ground Truth)
 ┗ 📜 requirements.txt  # 环境依赖
```
## 🙏 致谢与核心重构说明 (Acknowledgments & Refactoring)
本项目的基础工程骨架（Indexer / Retriever / Generator 模块化解耦设计）参考自优秀的轻量级开源项目 [OneRAG](https://github.com/你的原作者仓库链接)。在此向原作者致以诚挚的感谢！

在 OneRAG 的 `Future Roadmap` 中，原作者提出了许多面向企业级和高阶场景的架构设想。结合数学建模竞赛（MCM）论文的严苛解析需求与我本地的算力，**本项目不仅解决了实际业务痛点，还全量落地并超越了原项目 Roadmap 中的核心高阶特性：**

**🌟 我的核心增量贡献 (My Contributions)：**

1. **攻克 "Layout-aware PDF parsing" (原 Phase 1 设想)**
   * **痛点**：原版使用定长 512 Tokens 滑动窗口与基础 PDF 解析，导致美赛论文中的 LaTeX 公式与排版全毁。
   * **重构**：引入 `Marker` 视觉解析引擎，实现高保真 Markdown 还原；并升级为 `Parent-Document` (1000/200 tokens) 父子分块策略，彻底解决长文本语义断裂。
2. **实现 "Hybrid search" & "Local embedding" (原 Phase 1 设想)**
   * **痛点**：原版依赖线上 API 与单纯的 FAISS Cosine 检索，无法有效召回低频专业术语。
   * **重构**：废弃纯线上方案，利用本地 GPU 算力私有化部署 `BAAI/bge-m3`；手工构建了基于 `RRF` 算法的 `BM25 + Dense` 混合检索器。
3. **落地 "GPU-accelerated indexing" (原 Phase 2 设想)**
   * **痛点**：原版仅具备基础检索能力，缺乏对检索质量的精细化控制与资源利用。
   * **重构**：将底层升级为 `ChromaDB + LocalFileStore` 的双库联动架构，并利用 CUDA 挂载 `bge-reranker-v2-m3` Cross-Encoder，实现了端侧的 GPU 加速重排序与上下文截断。
4. **使用量化评估闭环 (超越原项目规划)**
   * **重构**：脱离“肉眼调参”，从零搭建了基于 `Ragas` 框架的自动化评测 Pipeline，实现了 `Context Recall 1.0` 与 `Context Precision 0.99` 的检索指标，完成量化驱动的架构调优。

## 注意！如果你拥有 NVIDIA GPU，请根据 PyTorch 官网 安装对应的 CUDA 版本；如果没有，可以安装 CPU 版的 torch。

## 结语
整个项目的构成时间较短，且数据库和测试并没有经过太多的考量和实现。但是确实是将我的想法真正的落地了。再次感谢知乎大佬  苏子Ansel  的OneRag项目给我的启发，可以说我是站在巨人的肩膀上完成了整个项目！（虽然还是很玩具）
