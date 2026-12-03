@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==========================================
echo    RAG + Agent 智能问答系统 - 一键启动
echo ==========================================
echo.

REM ---------- 1. 检查虚拟环境 ----------
if not exist ".venv\Scripts\python.exe" (
    echo [1/6] 未找到虚拟环境，正在创建 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败，请先安装 Python 3.10 以上版本并加入 PATH。
        pause
        exit /b 1
    )
) else (
    echo [1/6] 虚拟环境已就绪
)

REM ---------- 2. 检查依赖 ----------
if not exist ".venv\Lib\site-packages\langchain" (
    echo [2/6] 首次运行，正在安装依赖，请耐心等待 ...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
) else (
    echo [2/6] 依赖已安装
)

REM ---------- 3. 检查配置文件 ----------
if not exist ".env" (
    echo [3/6] 未找到 .env，已从 .env.example 复制一份
    copy ".env.example" ".env" >nul
    echo       请打开 .env 填写 LLM_API_KEY 后，重新运行本脚本。
    pause
    exit /b 1
) else (
    echo [3/6] 配置文件 .env 已就绪
)

REM ---------- 4. 启动 MySQL（历史对话要用）----------
sc query MYSQL80 2>nul | findstr RUNNING >nul
if errorlevel 1 (
    echo [4/6] MySQL 未运行，正在启动 ...
    net start MYSQL80 >nul 2>&1
    if errorlevel 1 (
        echo       需要管理员权限，正在申请提权，弹窗请点“是” ...
        powershell -NoProfile -Command "Start-Process -FilePath net -ArgumentList 'start','MYSQL80' -Verb RunAs" >nul 2>&1
        timeout /t 8 /nobreak >nul
    )
    sc query MYSQL80 2>nul | findstr RUNNING >nul
    if errorlevel 1 (
        echo       启动失败：「历史对话」会不可用，可手动执行 net start MYSQL80
    ) else (
        echo       MySQL 已启动，历史对话可用
    )
) else (
    echo [4/6] MySQL 已在运行，历史对话可用
)

REM ---------- 5. 启动后端（端口已被占用说明已在运行，跳过）----------
netstat -ano | findstr LISTENING | findstr /R /C:":8000 " >nul
if errorlevel 1 (
    echo [5/6] 启动后端 8000 ...
    start "RAG后端" cmd /k ".venv\Scripts\python.exe -m uvicorn app.main:app --port 8000"
    echo       等待后端就绪 ...
    timeout /t 12 /nobreak >nul
) else (
    echo [5/6] 8000 端口已被占用，后端已在运行，跳过启动
)

REM ---------- 5. 启动前端（端口已被占用说明已在运行，跳过）----------
netstat -ano | findstr LISTENING | findstr /R /C:":8501 " >nul
if errorlevel 1 (
    echo [6/6] 启动前端 8501 ...
    REM --server.headless true：不让 streamlit 自己再弹一个浏览器窗口
    start "RAG前端" cmd /k ".venv\Scripts\python.exe -m streamlit run frontend\streamlit_app.py --server.port 8501 --server.headless true"
    timeout /t 8 /nobreak >nul
) else (
    echo [6/6] 8501 端口已被占用，前端已在运行，跳过启动
)

REM 只打开一次浏览器
start "" http://localhost:8501

echo.
echo 启动完成：
echo    页面        http://localhost:8501
echo    接口文档    http://localhost:8000/docs
echo.
echo 提示：关闭本窗口不影响服务；要停止请关掉“RAG后端”和“RAG前端”两个窗口。
echo.
pause
