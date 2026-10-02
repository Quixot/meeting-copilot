@echo off
setlocal
cd /d "%~dp0..\desktop"
call npm.cmd run dev
