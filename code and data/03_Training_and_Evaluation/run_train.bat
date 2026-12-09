@echo off
setlocal
cd /d "%~dp0"

rem Optional: path of the patched ultralytics source tree, e.g. set ULTRA_SRC=F:\YOLOV11GAI
if not "%ULTRA_SRC%"=="" set PYTHONPATH=%ULTRA_SRC%;%PYTHONPATH%
set PYTHONPATH=%~dp0stubs;%PYTHONPATH%

rem Optional: Python interpreter, e.g. set YOLO_PYTHON=F:\YOLOV11GAI\.venv_cu128\Scripts\python.exe
set PYTHON=python
if not "%YOLO_PYTHON%"=="" set PYTHON=%YOLO_PYTHON%

rem --loss 1 = final model (weighted loss); --loss 0 = structural ablation
"%PYTHON%" train_final.py ^
  --yaml "..\01_Model_and_Results\4-1-4.yaml" ^
  --data "..\05_Data\mydata.yaml" ^
  --project runs --name final --loss 1

pause
