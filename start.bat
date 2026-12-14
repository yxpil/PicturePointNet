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
echo   --- talk -----------------------------------------------------------
echo    [1]  Chat with router         arithmetic goes to ops, talk to chat
echo    [2]  Chat without router      reproduces the 1+2=? answered as comfort
echo    [3]  Ask HANA questions       statistical engine, zero training
echo    [4]  Ask HANA questions       hybrid engine, 442k params
echo.
echo   --- arithmetic -----------------------------------------------------
echo    [5]  Train arithmetic         generates ~23k problems, ~26s CPU
echo    [6]  Evaluate arithmetic      lookup / operators / learned, 3 splits
echo    [7]  Operator self-test       picture arithmetic vs Python integers
echo    [8]  Skip training test       leave-one-op-out + few-shot curve
echo    [9]  Penalty training test    wrong-answer penalty + RGB penalty map
echo.
echo   --- see the pictures -----------------------------------------------
echo    [10] Weight + gradient images W1 as 96x72 pictures
echo    [11] MoE + freezing picture   3 panels, frozen bytes identical
echo    [12] Rebuild all pictures     weights, math, chat, MoE, skip, penalty
echo    [13] Open textures folder     experiments\textures
echo.
echo   --- hardware -------------------------------------------------------
echo    [14] NPU benchmark            Intel AI Boost via OpenVINO
echo    [15] GPU benchmark            old APIs (DML/OpenCL) + cuBLAS
echo.
echo   --- misc -----------------------------------------------------------
echo    [16] Rebuild chat dataset     35 intents in data\daily_chat.json
echo    [17] Sync to ModelScope       upload changed files (needs token)
echo    [18] Open online pages        ModelScope + GitHub
echo.
echo   --- pixel networks (new) -------------------------------------------
echo    [19] Multi-domain chat        7 dialogue domains, zero-param routing
echo    [20] Pixel network test       per-pixel micro nets vs zero-param
echo    [21] Multi-domain chat        routed by trained per-pixel PixelNet
echo    [22] Layered picture net      chat routed by 3-layer RGBA image net
echo    [23] Layered net test         depth sweep + point-to-point anatomy
echo.
echo   --- picture layers (new) -------------------------------------------
echo    [24] Picture-layer chat       routed by FF + pool picture stack
echo    [25] Picture-layer test       feedforward / pooling stack + visual
echo.
echo   --- convolution / n-gram (new) -------------------------------------
echo    [26] Conv/N-gram chat         routed by conv / n-gram picture net
echo    [27] Conv/N-gram test         shared conv, n-gram, multi-channel CNN
echo.
echo   --- sparse attention / frontier pictures (new) ---------------------
echo    [28] Attention chat          routed by sparse attention picture net
echo    [29] Attention test          full / sparse / multi-head + 80ep long
echo.
echo   --- big picture / deep stack (new) ---------------------------------
echo    [30] Big picture chat        32x32 deep picture stack (5 layers)
echo    [31] Big picture train       16/32 size, 1..11 layers, from scratch
echo    [0]  Exit
echo.
set "CHOICE="
set /p "CHOICE=  Select an option: "

if "%CHOICE%"=="1"  goto chat_router
if "%CHOICE%"=="2"  goto chat_plain
if "%CHOICE%"=="3"  goto qa_stat
if "%CHOICE%"=="4"  goto qa_hybrid
if "%CHOICE%"=="5"  goto math_train
if "%CHOICE%"=="6"  goto math_eval
if "%CHOICE%"=="7"  goto ops_selftest
if "%CHOICE%"=="8"  goto eval_skip
if "%CHOICE%"=="9"  goto eval_penalty
if "%CHOICE%"=="10" goto viz_weights
if "%CHOICE%"=="11" goto viz_moe
if "%CHOICE%"=="12" goto viz_all
if "%CHOICE%"=="13" goto open_textures
if "%CHOICE%"=="14" goto bench_npu
if "%CHOICE%"=="15" goto bench_gpu
if "%CHOICE%"=="16" goto build_chat
if "%CHOICE%"=="17" goto sync_hub
if "%CHOICE%"=="18" goto open_pages
if "%CHOICE%"=="19" goto pixel_chat
if "%CHOICE%"=="20" goto pixel_eval
if "%CHOICE%"=="21" goto pixel_chat_net
if "%CHOICE%"=="22" goto layered_chat
if "%CHOICE%"=="23" goto layered_eval
if "%CHOICE%"=="24" goto stack_chat
if "%CHOICE%"=="25" goto stack_eval
if "%CHOICE%"=="26" goto conv_chat
if "%CHOICE%"=="27" goto conv_eval
if "%CHOICE%"=="28" goto attn_chat
if "%CHOICE%"=="29" goto attn_eval
if "%CHOICE%"=="30" goto big_chat
if "%CHOICE%"=="31" goto big_eval
if "%CHOICE%"=="0"  goto done
goto menu


rem ===================== talk =====================

:chat_router
cls
echo.
echo   Router mode: arithmetic goes to the operator expert, talk to chat.
echo   Try: 1+2=?  12*34  100/7  999*999
echo        greetings / who are you / asking the way / ordering food
echo.
%PY% scripts\chat.py
echo.
pause
goto menu

:chat_plain
cls
echo.
echo   Router OFF - this is the old behaviour, kept on purpose:
echo   1+2=? gets answered as an emotional reply (mood_happy about 0.19).
echo   Use it to see what the gate actually fixes.
echo.
%PY% scripts\chat.py --no-route
echo.
pause
goto menu

:qa_stat
cls
echo.
echo   Statistical engine: hash textures + nearest neighbour, 0 parameters.
echo.
%PY% scripts\demo.py
echo.
pause
goto menu

:qa_hybrid
cls
echo.
echo   Hybrid engine: same textures plus a trained readout layer.
echo.
%PY% scripts\demo.py --engine hybrid
echo.
pause
goto menu


rem ===================== arithmetic =====================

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
echo   Three splits x three methods: lookup / picture operators / learned.
echo   Watch the extrapolate column: operators stay exact, learning drops to 0.
echo.
%PY% scripts\eval_math.py
echo.
pause
goto menu

:ops_selftest
cls
echo.
echo   Checking picture arithmetic (outer product + diagonal fold + carry)
echo   against plain Python integers on random problems.
echo.
%PY% -m ppn.math_ops
echo.
pause
goto menu

:eval_skip
cls
echo.
echo   Skipping training:
echo     A) train on three ops, test the skipped one (leave-one-op-out)
echo     B) few-shot curve: 1%% .. 100%% of the training samples
echo   Takes about one minute on CPU.
echo.
%PY% scripts\eval_skip.py
echo.
echo   Drawing experiments\textures\skip_inspire.png
%PY% scripts\make_skip_visual.py
echo.
pause
goto menu

:eval_penalty
cls
echo.
echo   Wrong-answer penalty training:
echo     wrong on any digit -> loss weight x2 next epoch
echo     baseline vs penalty on all four ops, plus strength sweep
echo   Takes about two minutes on CPU.
echo.
%PY% scripts\eval_penalty.py
echo.
echo   Drawing experiments\textures\penalty_rgb.png
%PY% scripts\make_penalty_visual.py
echo.
pause
goto menu


rem ===================== pictures =====================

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

:viz_moe
cls
echo.
echo   Drawing the MoE picture: gate / frozen expert / trainable expert.
echo.
%PY% scripts\make_moe_visual.py
echo.
echo   Output: experiments\textures\moe_freeze.png
start "" "%~dp0experiments\textures"
pause
goto menu

:viz_all
cls
echo.
echo   [1/12] weights and gradients
%PY% scripts\make_training_visual.py
echo   [2/12] arithmetic pictures
%PY% scripts\make_math_visual.py
echo   [3/12] chat confusion matrix
%PY% scripts\make_chat_visual.py
echo   [4/12] MoE and freezing
%PY% scripts\make_moe_visual.py
echo   [5/12] skip / few-shot
%PY% scripts\make_skip_visual.py
echo   [6/12] RGB penalty map
%PY% scripts\make_penalty_visual.py
echo   [7/12] pixel networks and colour relations
%PY% scripts\make_pixelnet_visual.py
echo   [8/12] layered picture network and point-to-point anatomy
%PY% scripts\make_layered_visual.py
echo   [9/12] convolution / n-gram picture layers
%PY% scripts\make_conv_visual.py
echo   [10/12] sparse attention picture network (mask atlas / learned attention)
%PY% scripts\make_attention_visual.py
echo   [11/12] frontier technique picture dictionary
%PY% scripts\make_frontier_visual.py
echo   [12/12] big 32x32 deep picture stack (layers unfolded)
%PY% scripts\make_big_picture_visual.py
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


rem ===================== hardware =====================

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


rem ===================== misc =====================

:build_chat
cls
echo.
echo   Regenerating the daily chat dataset (35 intents).
echo.
%PY% scripts\build_daily_chat.py
echo.
pause
goto menu

:sync_hub
cls
echo.
echo   Uploads only changed files to the ModelScope model repo.
echo   Needs an API token:  set MODELSCOPE_API_TOKEN=xxx
echo.
if not defined MODELSCOPE_API_TOKEN (
  echo   [!] MODELSCOPE_API_TOKEN is not set in this window.
  echo       Run:  set MODELSCOPE_API_TOKEN=your-token
  echo       then start this launcher again.
  echo.
  pause
  goto menu
)
%PY% scripts\sync_modelscope.py --apply
echo.
pause
goto menu

:open_pages
start "" "https://modelscope.cn/models/Yxpilow/PicturePointNet"
start "" "https://github.com/yxpil/PicturePointNet"
goto menu


rem ===================== pixel networks =====================

:pixel_chat
cls
echo.
echo   Multi-domain chat: elder / ecommerce / psychology / medical /
echo   travel / encyclopedia / daily. Router picks a domain, then replies
echo   by the nearest training question inside that domain.
echo   Try: I want a refund / I feel dizzy / Forbidden City / I am sad
echo   (type Chinese at the prompt)
echo.
%PY% scripts\chat_multi.py
echo.
pause
goto menu

:pixel_eval
cls
echo.
echo   Multi-source dialogue routing: 7 domains, 3500 train / 840 test.
echo   zero-param prototype vs shared 1x1 conv vs per-pixel micro nets.
echo   Takes about 70s on CPU, then draws pixel_network.png
echo.
%PY% scripts\eval_pixel_net.py
echo.
%PY% scripts\make_pixelnet_visual.py
echo.
start "" "%~dp0experiments\textures"
pause
goto menu

:pixel_chat_net
cls
echo.
echo   Same multi-domain chat, but domain routing uses the trained PixelNet
echo   (256 independent 4x8 micro networks plus colour relation propagation).
echo.
%PY% scripts\chat_multi.py --net
echo.
pause
goto menu


rem ===================== layered picture networks =====================

:layered_chat
cls
echo.
echo   Multi-domain chat routed by a layered picture network:
echo   every layer is one 16x16 RGBA image (RGB = features, A = gate),
echo   per-pixel 4x4 micro nets, neighbour colour relation propagation.
echo.
%PY% scripts\chat_multi.py --layered
echo.
pause
goto menu

:layered_eval
cls
echo.
echo   Deep picture network: depth 1..4 plus ablations (about 6 min on CPU),
echo   then the layer-by-layer + point-to-point anatomy picture is drawn.
echo.
%PY% scripts\eval_layered_net.py
echo.
%PY% scripts\make_layered_visual.py
echo.
start "" "%~dp0experiments\textures"
pause
goto menu


rem ===================== picture layers (FF + pooling) =====================

:stack_chat
cls
echo.
echo   Multi-domain chat routed by a picture stack:
echo   every layer maps one RGBA image to another RGBA image.
echo   stack = FF -> MaxPool -> FF -> MaxPool -> FF -> readout
echo.
%PY% scripts\chat_multi.py --stack
echo.
pause
goto menu

:stack_eval
cls
echo.
echo   Picture-layer abstraction: feedforward, shared FF, colour relation,
echo   avg/max pooling stacks plus long runs (about 6 min on CPU),
echo   then the layer cards / pipeline / pooling anatomy picture is drawn.
echo.
%PY% scripts\eval_picture_layers.py
echo.
%PY% scripts\make_picture_layers_visual.py
echo.
start "" "%~dp0experiments\textures"
pause
goto menu


rem ===================== convolution / n-gram picture layers =====================

:conv_chat
cls
echo.
echo   Multi-domain chat routed by a convolution / n-gram picture network:
echo   each layer takes an RGBA picture (or a stack of RGBA pictures)
echo   and outputs another one - shared kernels, position bias, n-gram patch
echo   kernels, stride / pooling change the picture size layer by layer.
echo.
%PY% scripts\chat_multi.py --conv
echo.
pause
goto menu

:conv_eval
cls
echo.
echo   Convolution / n-gram picture layers on CPU:
echo   shared conv 3x3 / 5x5 (with/without position bias), position-specific
echo   2x2 / 3x3 n-gram kernels, stride and multi-size stacks, multi-channel
echo   conv picture nets, plus long 120-epoch runs (about 10 min on CPU).
echo   Then the layer cards / table / unfolded chain / kernel anatomy is drawn.
echo.
%PY% scripts\eval_conv_net.py
echo.
%PY% scripts\make_conv_visual.py
echo.
start "" "%~dp0experiments\textures"
pause
goto menu



rem ===================== sparse attention picture networks =====================

:attn_chat
cls
echo.
echo   Multi-domain chat routed by a sparse attention picture network:
echo   every head is one RGBA attention picture (who attends to whom, N x N).
echo   Window / dilated / block / global / top-k masks just black out edges:
echo   when a pixel attends to one region, other regions do not work.
echo.
%PY% scripts\chat_multi.py --attn
echo.
pause
goto menu

:attn_eval
cls
echo.
echo   Sparse attention picture layers on CPU:
echo   full, sliding window, dilated, block-sparse, global+window, top-k
echo   dynamic sparsity, multi-head (full vs mixed sparse), two layers and
echo   80-epoch long runs (about 30 min wall clock with 6 parallel jobs).
echo   Then the mask atlas / comparison / learned attention maps are drawn,
echo   plus the frontier technique picture dictionary.
echo.
%PY% scripts\eval_attention.py --jobs 6
echo.
%PY% scripts\make_attention_visual.py
%PY% scripts\make_frontier_visual.py
echo.
start "" "%~dp0experiments\textures"
pause
goto menu


rem ===================== big picture / deep stack =====================

:big_chat
cls
echo.
echo   Multi-domain chat routed by a 32x32 deep picture stack:
echo   every layer is a 32x32 RGBA image. Stack for the saved model:
echo   FF 32x32 -> MaxPool 16x16 -> FF -> MaxPool 8x8 -> FF -> readout.
echo.
%PY% scripts\chat_multi.py --big-deep
echo.
pause
goto menu

:big_eval
cls
echo.
echo   From-scratch training of bigger (32x32) and deeper picture stacks:
echo     16x16 baseline (1/5/8 layers) vs 32x32 (1/3/4/5/8/11 layers),
echo     n-gram conv stacks, plus 80-epoch long runs.
echo   Takes about 9 min on CPU with 8 parallel workers.
echo   Then big_picture_network.png is drawn.
echo.
%PY% scripts\eval_big_picture.py --jobs 8
echo.
%PY% scripts\make_big_picture_visual.py
echo.
start "" "%~dp0experiments\textures"
pause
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
