@rem SPDX-License-Identifier: BSD-3-Clause
@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "out=..\target\release"
if not exist "%out%" mkdir "%out%" || exit /b 1
where nvcc.exe >nul 2>&1 || (
  echo CUDA Toolkit with nvcc.exe is required for the Windows encoder. 1>&2
  exit /b 1
)
set "VS="
for /f "usebackq tokens=*" %%i in (
  `"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`
) do set "VS=%%i"
if not defined VS (
  echo Install the Visual Studio C++ x64 build tools before building the CUDA helper. 1>&2
  exit /b 1
)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
cl /nologo /utf-8 /std:c++17 /O2 /MD /EHsc /c /DENCODE_ONLY pack.cpp /Fo"%out%\pack.obj" || exit /b 1

nvcc -DCOALESCED -O3 -std=c++17 -Xcompiler /utf-8 -Xcompiler /MD --cudart hybrid ^
 -gencode=arch=compute_75,code=[sm_75,compute_75] -gencode=arch=compute_86,code=sm_86 ^
 learn.cu helper.cpp "%out%\pack.obj" cublas.lib -o "%out%\onpx-fit.exe" || exit /b 1
