@echo off
rem build the s8 xmx dpas layout probe
setlocal
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force >nul 2>&1
cd /d %~dp0
icx -fsycl -Qstd=c++17 /EHsc s8dpas-probe.cpp -Fe:"s8dpas-probe.exe" || exit /b 1
echo built
