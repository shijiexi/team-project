@echo off
cd /d "%~dp0"
if not exist "predict.py" goto :incomplete
if not exist "predictor.py" goto :incomplete
if not exist "config.py" goto :incomplete
if not exist "requirements.txt" goto :incomplete
if not exist "data\bilibili_videos.csv" goto :incomplete
if not exist "artifacts\quality_model.joblib" goto :incomplete
goto :files_ok

:incomplete
echo.
echo ============================================================
echo   文件不完整，无法启动！
echo.
echo   你现在只拿到了 start-cli.bat 这一个启动器，
echo   它还需要同一文件夹里的这些文件才能运行（缺一不可）:
echo     predict.py / predictor.py / config.py / features.py
echo     requirements.txt / data\bilibili_videos.csv
echo     artifacts\quality_model.joblib
echo.
echo   请向发给你的人重新要【完整压缩包】（不要只发这一个 bat）：
echo     1. 把压缩包复制到电脑上，右键「全部解压缩」
echo     2. 打开解压出来的文件夹（里面有 30 多个文件）
echo     3. 再双击 start-cli.bat
echo ============================================================
echo.
pause
exit /b 1

:files_ok
title B站视频内容质量诊断器 · 网页版

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 首次运行：正在创建虚拟环境...
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 (
    python -m venv .venv
  ) else (
    py -3 -c "import sys" >nul 2>nul
    if not errorlevel 1 (
      py -3 -m venv .venv
    ) else (
      echo.
      echo 没检测到可用的 Python：请先安装 Python 3.10 或更高版本，安装时勾选 "Add python.exe to PATH"，再重新双击本文件。
      pause
      exit /b 1
    )
  )
  if not exist ".venv\Scripts\python.exe" (
    echo.
    echo 创建失败：请确认 Python 3.10+ 已正确安装，并勾选 "Add python.exe to PATH"，然后重新双击本文件。
    pause
    exit /b 1
  )
)

".venv\Scripts\python.exe" -c "import flask, sklearn, pandas, numpy, joblib, requests" >nul 2>nul
if errorlevel 1 (
  echo [2/3] 正在安装依赖（首次约 1-3 分钟，需要联网）...
  ".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt -i https://pypi.org/simple
  if errorlevel 1 (
    echo.
    echo 依赖安装失败：请检查网络后重新双击本文件。
    pause
    exit /b 1
  )
)

if not exist "artifacts\quality_model.joblib" (
  echo [3/3] 还没有模型，正在训练（约 90 秒）...
  if not exist "data\bilibili_videos.csv" (
    echo 缺少原始数据，正在从 B 站采集（约 10 分钟）...
    ".venv\Scripts\python.exe" collect.py
  )
  ".venv\Scripts\python.exe" train.py
  if errorlevel 1 (
    echo 训练失败，请把上面的报错信息截图保存。
    pause
    exit /b 1
  )
)

echo.
if not exist "artifacts\prescreen_model.joblib" (
  echo 正在训练发布前分流模型（约 10 秒）...
  ".venv\Scripts\python.exe" prescreen.py train
  if errorlevel 1 (
    echo 发布前分流模型训练失败，请把上面的报错信息截图保存。
    pause
    exit /b 1
  )
)

echo 正在启动网页版诊断台，浏览器会自动打开 http://127.0.0.1:5000
echo 使用期间请不要关闭这个黑色窗口；要停止请按 Ctrl+C 或直接关闭它。
echo.
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
  echo.
  echo 程序异常退出，请把上面的报错信息截图保存。
  pause
)
