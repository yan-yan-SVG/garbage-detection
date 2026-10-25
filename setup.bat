@echo off
REM ============================================================
REM  GarbageDetection 一键环境配置
REM
REM  用法：双击本文件，或在命令行执行  setup.bat
REM
REM  会在项目下创建独立的 .venv 虚拟环境并装齐依赖。
REM  为什么不直接用系统 Python？
REM  - 版本冲突（torch / opencv / PyQt5 对 Python 版本敏感）
REM  - 换机器时环境不可复现，简历项目面试时需要一键跑起来
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo  GarbageDetection 环境配置
echo ============================================================
echo.

REM ---------- 1. 找一个可用的 Python ----------
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [错误] 没有找到 Python，请先安装 Python 3.10 ~ 3.12
    echo        下载地址 https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [1/4] 使用 Python: %PY%

REM ---------- 2. 建虚拟环境 ----------
if exist ".venv\Scripts\python.exe" (
    echo [2/4] 虚拟环境已存在，跳过创建
) else (
    echo [2/4] 创建虚拟环境 .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败
        pause
        exit /b 1
    )
)
set "VPY=.venv\Scripts\python.exe"

REM ---------- 3. 装依赖 ----------
echo [3/4] 安装依赖（首次约 10-20 分钟，取决于网速）...
"%VPY%" -m pip install --upgrade pip -q
"%VPY%" -m pip install -r requirements.txt -q
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络
    pause
    exit /b 1
)

REM ---------- 4. 自检 ----------
echo [4/4] 环境自检 ...
"%VPY%" -c "import torch, ultralytics, cv2, PyQt5; print('  torch', torch.__version__); print('  ultralytics', ultralytics.__version__); print('  opencv', cv2.__version__); print('  PyQt5 OK')"
if errorlevel 1 (
    echo [错误] 自检未通过
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  配置完成
echo ============================================================
echo   启动界面   : .venv\Scripts\python.exe MainProgram.py
echo   命令行检测 : .venv\Scripts\python.exe detect_cli.py TestFiles\ --export-csv
echo   模型评测   : .venv\Scripts\python.exe eval_model.py
echo   界面自检   : .venv\Scripts\python.exe ui_selfcheck.py
echo.
pause
