@echo off
REM Builds dist\ManKas\ManKas.exe  (needs Python 3.10 - 3.12 from python.org)
REM
REM   build.bat            every algorithm, PyTorch for the CPU
REM   build.bat lite       smallest app: the large libraries are left out, their algorithms say "needs install"
REM   build.bat cuda URL   NVIDIA GPU; URL is the CUDA "index-url" shown on pytorch.org
REM   build.bat directml   AMD, Intel and other GPUs through DirectML
setlocal
cd /d "%~dp0"
set KIND=%1
if "%KIND%"=="" set KIND=cpu
if "%KIND%"=="cuda" if "%~2"=="" (echo Give the CUDA index-url from pytorch.org: build.bat cuda https://download.pytorch.org/whl/cuXXX & goto :fail)
set PY=python
py -3.12 -V >nul 2>&1 && set PY=py -3.12
%PY% -c "import sys; sys.exit(0 if (3,10) <= sys.version_info < (3,13) else 1)" || (echo Install Python 3.12 from python.org first. & goto :fail)
%PY% -m venv .venv-%KIND% || goto :fail
call .venv-%KIND%\Scripts\activate.bat
python -m pip install --upgrade pip || goto :fail
pip install -r requirements.txt pyinstaller || goto :fail
REM Native window. If this cannot install, the app opens in an Edge app window instead.
pip install pywebview || echo pywebview not installed - the app will use an Edge window.
if "%KIND%"=="lite" goto :build
if "%KIND%"=="cpu" pip install -r requirements-torch.txt || goto :fail
if "%KIND%"=="cuda" pip install -r requirements-torch.txt --index-url %2 || goto :fail
if "%KIND%"=="directml" pip install -r requirements-directml.txt || goto :fail
pip install -r requirements-algorithms.txt || goto :fail
:build
python tests\test_engine.py || goto :fail
if "%KIND%"=="lite" (python tools\build.py --lite || goto :fail) else (python tools\build.py || goto :fail)
echo.
echo Done. Run dist\ManKas\ManKas.exe
pause
exit /b 0
:fail
echo.
echo BUILD FAILED. Copy the text above to report the problem.
pause
exit /b 1
