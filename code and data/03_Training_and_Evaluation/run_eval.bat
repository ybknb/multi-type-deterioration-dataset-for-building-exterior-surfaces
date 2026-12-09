@echo off
setlocal
cd /d "%~dp0"

if not "%ULTRA_SRC%"=="" set PYTHONPATH=%ULTRA_SRC%;%PYTHONPATH%
set PYTHONPATH=%~dp0stubs;%PYTHONPATH%

set PYTHON=python
if not "%YOLO_PYTHON%"=="" set PYTHON=%YOLO_PYTHON%

"%PYTHON%" eval_final.py ^
  --weights "..\01_Model_and_Results\best.pt" ^
  --data "..\05_Data\mydata.yaml"

pause
