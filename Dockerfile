FROM python:3.13-slim

WORKDIR /app

# 安装系统依赖（pymilvus/milvus-lite 编译需要 gcc）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝项目代码
COPY . .

# 创建数据目录
RUN mkdir -p data milvus_data

ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8501

# 同时启动后端 + 前端
CMD bash -c "\
    uvicorn app.main:app --host 0.0.0.0 --port 8000 & \
    streamlit run frontend/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"
