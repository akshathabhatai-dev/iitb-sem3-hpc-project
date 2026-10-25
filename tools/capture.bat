@echo off
rem Profiling captures, as walked through in docs\GUIDE_resnet50.md and docs\GUIDE_bert.md.
rem Works from cmd and PowerShell. -ExecutionPolicy Bypass: this machine blocks .ps1 files by default.
rem Usage: tools\capture.bat -Stage baseline -Tool nsys      (all options: see the top of tools\capture.ps1)
rem        tools\capture.bat -Stage baseline -Tool cold -RamMap "D:\Software\RAMMap\RAMMap.exe"   (elevated window)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0capture.ps1" %*
exit /b %ERRORLEVEL%
