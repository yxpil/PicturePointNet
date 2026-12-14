@echo off
rem ============================================================
rem  PicturePointNet - launcher (pure ASCII, double-click to run)
rem  Every layer of a neural net is treated as an RGBA picture.
rem ============================================================
setlocal
cd /d "%~dp0"
title PicturePointNet Launcher
color 07

rem ---------- locate a Python 3 interpreter ----------
set "PY="
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY goto nopython

rem ---------- check required packages ----------
set "DEPS=ok"
%PY% -c "import numpy, PIL" >nul 2>&1
if errorlevel 1 set "DEPS=missing"

:menu
cls
echo.
echo   ####################################################################
echo   #                                                                  #
echo   #   P i c t u r e P o i n t N e t                                  #
echo   #   every layer of a neural network is just a picture              #
echo   #                                                                  #
echo   ####################################################################
echo.
echo    interpreter : %PY%
echo    packages    : %DEPS%
echo.
if "%DEPS%"=="missing" echo    [!] numpy / Pillow missing. Run: %PY% -m pip install -e .
if "%DEPS%"=="missing" echo.
echo   --- chat -----------------------------------------------------------
echo    [1]  Chat with PPN             daily talk, 31 intents, 0 params
echo    [2]  Ask HANA questions        statistical engine, zero training
echo    [3]  Ask HANA questions        hybrid engine, 442k params
echo.
echo   --- arithmetic from textures ---------------------------------------
echo    [4]  Train arithmetic          generates ~23k problems, ~26s CPU
echo    [5]  Evaluate arithmetic       train / heldout / extrapolate
echo.
echo   --- see the pictures -----------------------------------------------
echo    [6]  Rebuild weight pictures   W1 as 96x72 images + gradients
echo    [7]  Rebuild all pictures      weights, math, chat matrix
echo    [8]  Open textures folder      experiments\textures
echo.
echo   --- hardware -------------------------------------------------------
echo    [9]  NPU benchmark             Intel AI Boost via OpenVINO
echo   [10] GPU benchmark             old APIs (DML/OpenCL) + cuBLAS
echo.
echo   --- misc -----------------------------------------------------------
echo    [11] Rebuild chat dataset      regenerate data\daily_chat.json
echo    [12] Open online pages         ModelScope + GitHub
echo    [0]  Exit
echo.
set "CHOICE="
set /p "CHOICE=  Select an option: "

if "%CHOICE%"=="1"  goto chat
if "%CHOICE%"=="2"  goto qa_stat
if "%CHOICE%"=="3"  goto qa_hybrid
if "%CHOICE%"=="4"  goto math_train
if "%CHOICE%"=="5"  goto math_eval
if "%CHOICE%"=="6"  goto viz_weights
if "%CHOICE%"=="7"  goto viz_all
if "%CHOICE%"=="8"  goto open_textures
if "%CHOICE%"=="9"  goto bench_npu
if "%CHOICE%"=="10" goto bench_gpu
if "%CHOICE%"=="11" goto build_chat
if "%CHOICE%"=="12" goto open_pages
if "%CHOICE%"=="0"  goto done
goto menu


rem ===================== tasks =====================

:chat
cls
echo.
echo   Daily chat mode. Type a message and press Enter, type q to quit.
echo   Try: greetings, "who are you", asking the way, ordering food,
echo        shopping, or telling PPN you feel down.
echo.
%PY% scripts\chat.py
echo.
pause
goto menu

:qa_stat
cls
echo.
echo   Statistical engine: hash textures + nearest neighbour, 0 parameters.
echo   Type a question, q to quit.
echo.
%PY% scripts\demo.py
echo.
pause
goto menu

:qa_hybrid
cls
echo.
echo   Hybrid engine: same textures plus a trained readout layer.
echo   Type a question, q to quit.
echo.
%PY% scripts\demo.py --engine hybrid
echo.
pause
goto menu

:math_train
cls
echo.
echo   Generating arithmetic problems and training MathNet. Takes ~26s.
echo.
%PY% scripts\build_math.py
echo.
pause
goto menu

:math_eval
cls
echo.
echo   Three splits: in-train, heldout combos, out-of-range extrapolation.
echo.
%PY% scripts\eval_math.py
echo.
pause
goto menu

:viz_weights
cls
echo.
echo   Rendering W1 (6912 x 36) as 36 pictures of 96 x 72 pixels.
echo.
%PY% scripts\make_training_visual.py
echo.
echo   Output: experiments\textures\training_weights.png
start "" "%~dp0experiments\textures"
pause
goto menu

:viz_all
cls
echo.
echo   [1/3] weights and gradients
%PY% scripts\make_training_visual.py
echo   [2/3] arithmetic textures
%PY% scripts\make_math_visual.py
echo   [3/3] chat confusion matrix
%PY% scripts\make_chat_visual.py
echo.
echo   All images refreshed in experiments\textures
start "" "%~dp0experiments\textures"
pause
goto menu

:open_textures
if not exist "%~dp0experiments\textures" (
  echo   Folder not found: experiments\textures
  pause
  goto menu
)
start "" "%~dp0experiments\textures"
goto menu

:bench_npu
cls
echo.
echo   OpenVINO NPU benchmark. Falls back with a message if no NPU.
echo.
%PY% scripts\bench_npu_bulk.py
echo.
pause
goto menu

:bench_gpu
cls
echo.
echo   [1/2] new API: CuPy / cuBLAS
%PY% scripts\bench_gpu.py
echo.
echo   [2/2] old APIs: DirectML, PyOpenCL, OpenCV UMat
%PY% scripts\bench_gpu_legacy.py
echo.
pause
goto menu

:build_chat
cls
echo.
echo   Regenerating the daily chat dataset (31 intents).
echo.
%PY% scripts\build_daily_chat.py
echo.
pause
goto menu

:open_pages
start "" "https://modelscope.cn/models/Yxpilow/PicturePointNet"
start "" "https://github.com/yxpil/PicturePointNet"
goto menu


rem ===================== helpers =====================

:nopython
cls
echo.
echo   [ERROR] Python 3.10+ was not found on this machine.
echo.
echo   Install it from https://www.python.org/downloads/
echo   and tick "Add python.exe to PATH", then run this file again.
echo.
pause
goto done

:done
endlocal
exit /b 0
