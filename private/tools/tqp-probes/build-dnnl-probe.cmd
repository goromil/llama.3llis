@echo off
rem build the dnnl gemm dtype probe (needs oneDNN from the oneAPI bundle)
setlocal
set REPO=C:\Users\gorom\source\ai\agentai\llama.cpp
set DNNL=C:\Program Files (x86)\Intel\oneAPI\dnnl\latest
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force >nul 2>&1
cd /d %~dp0
icx -fsycl -Qstd=c++17 /EHsc /I "%DNNL%\include" dnnl-gemm-probe.cpp /link "/LIBPATH:%DNNL%\lib" dnnl.lib -Fe:"dnnl-gemm-probe.exe" || exit /b 1
echo built
