@echo off
chcp 65001 >nul
rem 桌面快捷启动：跳转到项目目录后，再运行项目里的 start-cli.bat
cd /d "E:\2026-12-24-12-56-18\bilibili-video-quality"
if not exist "start-cli.bat" (
  echo 找不到项目目录：E:\2026-12-24-12-56-18\bilibili-video-quality
  echo 请确认项目文件夹没有被移动或改名。
  pause
  exit /b 1
)
call start-cli.bat
