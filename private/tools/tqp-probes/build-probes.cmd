@echo off
rem build all ESIMD probes in this folder into .exe next to the sources
rem usage: build-probes.cmd [name]   (name without .cpp builds only that probe)
setlocal
set REPO=C:\Users\gorom\source\ai\agentai\llama.cpp
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force >nul 2>&1
cd /d %~dp0
if "%1"=="" (
  for %%f in (*.cpp) do (
    echo building %%f ...
    icx -fsycl -Qstd=c++17 -DGGML_COMMON_IMPL_CPP /I "%REPO%\ggml\src" "%%f" -Fe:"%%~nf.exe" || exit /b 1
  )
) else (
  icx -fsycl -Qstd=c++17 -DGGML_COMMON_IMPL_CPP /I "%REPO%\ggml\src" "%1.cpp" -Fe:"%1.exe" || exit /b 1
)
echo done
