# 📚 RAG + Agent 智能问答系统

基于 FastAPI + LangChain + Milvus-Lite 的智能问答系统，把 RAG 检索和多 Agent 编排合并成同一个对话入口：
用户直接提问，Supervisor 自动判断该查文档知识库、该算数、该读写文件，还是普通问答。

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| 后端框架 | FastAPI | REST 接口 + SSE 流式输出 + 自动 /docs |
| RAG 框架 | LangChain | 文档切分、向量检索、LLM 调用 |
| Agent 编排 | LangChain create_agent | Supervisor + 四个专家 Agent（LLM 路由），知识库专家即 RAG |
| 向量库 | Milvus-Lite | 本地嵌入式向量库，无需单独部署 |
| 前端 | Streamlit | 一个对话入口 + 侧边栏知识库管理 |
| 对话记忆 | MySQL | 保存最近 50 条问答（/chat 接口用） |
| 配置 | pydantic-settings + .env | 密钥管理 + 参数校验 |
| 跨域 | CORS | 允许前端跨域访问 |

## 项目目录

```
Rag/
├── app/
│   ├── main.py              # 统一入口：创建 app、CORS、挂载两组路由
│   ├── config.py            # 统一配置（.env）
│   ├── rag/                 # RAG 模块
│   │   ├── store.py         #   Milvus-Lite 建表 / 入库 / 检索 / 删除
│   │   ├── memory.py        #   MySQL 对话记忆
│   │   ├── pipeline.py      #   切分、rag_stream 核心链路
│   │   └── routes.py        #   /upload /chat /documents /history 等接口
│   └── agent/               # Agent 模块
│       ├── agent.py         #   模型工厂 + 单 agent 构造
│       ├── agents.py        #   四个专家 Agent 定义
│       ├── supervisor.py    #   Supervisor 编排（agent 即工具）
│       ├── tools.py         #   计算器 / 时间 / 文件读写工具
│       ├── knowledge_tools.py #  知识库检索工具（RAG 作为 Agent 能力）
│       └── routes.py        #   /agent/chat 等接口
├── frontend/
│   └── streamlit_app.py     # Streamlit 前端（一个对话入口）
├── tests/                   # Agent 离线测试（不需要 API Key）
├── .env.example             # 环境变量模板
├── requirements.txt         # Python 依赖
├── Dockerfile               # Docker 镜像构建
└── README.md
```

> `data/` 和 `milvus_data/` 目录在首次运行时自动创建，分别存放上传文档和向量库文件。

## 一、安装

```bash
# 1. 克隆项目（或在本地解压）
cd Rag

# 2. 创建虚拟环境
python -m venv venv

# 3. 激活虚拟环境
#    Windows PowerShell:
.\venv\Scripts\Activate.ps1
#    Linux / macOS:
source venv/bin/activate

# 4. 安装依赖
pip install -r requirements.txt
```

## 二、配置

```bash
# 复制环境变量模板
cp .env.example .env       # Linux / macOS
copy .env.example .env      # Windows

# 编辑 .env，填入你的 API Key 和接口地址
```

`.env` 关键配置项：

```ini
LLM_API_KEY=sk-你的密钥
LLM_BASE_URL=https://api.openai.com/v1    # 兼容 OpenAI 格式即可
LLM_MODEL=gpt-3.5-turbo
EMBEDDING_MODEL=text-embedding-ada-002
```

> 支持的模型供应商（只要兼容 OpenAI 格式）：
> - OpenAI: `https://api.openai.com/v1`
> - DeepSeek: `https://api.deepseek.com/v1`
> - 本地 Ollama: `http://localhost:11434/v1`

## 三、本地运行

需要开 **两个终端**，分别运行后端和前端。

**终端 1 — 启动 FastAPI 后端：**

```bash
uvicorn app.main:app --reload --port 8000
```

后端启动后可访问：
- Swagger 接口文档：http://localhost:8000/docs

**终端 2 — 启动 Streamlit 前端：**

```bash
streamlit run frontend/streamlit_app.py
```

前端页面：http://localhost:8501

## 四、使用流程

页面只有一个对话入口，RAG 和 Agent 已合并：

1. 在左侧「文档上传」选择文件，点击「上传入库」（不传文档也能正常聊）
2. 在底部输入框直接提问
3. 回答逐字流式展示；点开「🔀 调用过程」可以看到 Supervisor 把任务交给了哪个专家

Supervisor 的分工：

| 你问的内容 | 交给谁 |
|---|---|
| 上传文档里的内容、资料 | 知识库专家（内部走向量检索，即 RAG） |
| 数学计算 | 计算专家 |
| 读写项目内文件 | 文件专家 |
| 时间查询、闲聊、解释 | 通用问答 |

例如「帮我算 (128+72)*3/8，再把结果写进 result.txt」会依次调用计算专家和文件专家。

### 运行测试

Agent 部分的测试不需要 API Key，也不联网（用假模型）：

```bash
python -m pytest -v
```

## 五、Docker 部署

```bash
# 1. 构建镜像
docker build -t rag-qa-system .

# 2. 运行容器（映射两个端口）
docker run -d \
  --name rag-qa \
  -p 8000:8000 \
  -p 8501:8501 \
  -e LLM_API_KEY=sk-你的密钥 \
  -e LLM_BASE_URL=https://api.openai.com/v1 \
  -e LLM_MODEL=gpt-3.5-turbo \
  -e EMBEDDING_MODEL=text-embedding-ada-002 \
  rag-qa-system

# 3. 访问
#    后端 API 文档: http://localhost:8000/docs
#    前端页面:      http://localhost:8501
```

也可以挂载本地目录持久化数据：

```bash
docker run -d \
  --name rag-qa \
  -p 8000:8000 \
  -p 8501:8501 \
  -v ./data:/app/data \
  -v ./milvus_data:/app/milvus_data \
  -e LLM_API_KEY=sk-你的密钥 \
  -e LLM_BASE_URL=https://api.openai.com/v1 \
  -e LLM_MODEL=gpt-3.5-turbo \
  -e EMBEDDING_MODEL=text-embedding-ada-002 \
  rag-qa-system
```

## 六、接口说明

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/upload` | 上传文档（multipart/form-data，字段名 file） |
| GET | `/documents` | 已上传文件列表 |
| DELETE | `/documents/{filename}` | 删除单个文档及其向量 |
| DELETE | `/knowledge` | 清空知识库和原始文件 |
| POST | `/chat` | RAG 问答，SSE 流式（JSON body: `{"question": "..."}`） |
| GET | `/history` | 最近 50 条对话记录 |
| DELETE | `/history` | 清空对话记录 |
| POST | `/agent/chat` | Agent 问答，SSE 流式（JSON body: `{"message": "...", "thread_id": "..."}`） |
| GET | `/agent/sessions` | Agent 会话列表 |
| GET | `/agent/health` | Agent 健康检查 |
| GET | `/docs` | Swagger 接口文档（自动生成） |

## 七、常见问题

**Q: milvus-lite 在 Windows 上安装失败？**
A: 升级 pip 后重试 `pip install milvus-lite`；若仍失败，建议用 Docker 部署（Linux 容器内原生支持）。

**Q: 前端连不上后端？**
A: 确认 FastAPI 已启动且端口 8000 未被占用，检查防火墙设置。

**Q: 想用 DeepSeek 等国产模型？**
A: 在 `.env` 中修改 `LLM_BASE_URL` 和 `LLM_MODEL` 即可，只要接口兼容 OpenAI 格式。
