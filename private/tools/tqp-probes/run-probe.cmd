@echo off
rem run one probe exe with the oneAPI runtime + GPU filter (required, else RC=-1073741515)
rem usage: run-probe.cmd tqp-dp2-probe [mode args...]
setlocal
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force >nul 2>&1
set SYCL_DEVICE_FILTER=level_zero:gpu
cd /d %~dp0
%1.exe %2 %3 %4 %5
echo rc=%ERRORLEVEL%
