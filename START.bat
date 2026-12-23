@rem SPDX-License-Identifier: BSD-3-Clause
@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PATH=%SystemRoot%\System32;%SystemRoot%"
if not exist "%~dp0bin\onpx-demo.exe" (
  echo Extract the complete ONPX ZIP into a writable folder first.
  if not defined ONPX_NO_PAUSE (
    echo Press any key to close this window.
    pause >nul
  )
  exit /b 1
)
"%~dp0bin\onpx-demo.exe" "%~f1"
set "status=%errorlevel%"
echo.
if not defined ONPX_NO_PAUSE (
  echo Press any key to close this window.
  pause >nul
)
exit /b %status%
