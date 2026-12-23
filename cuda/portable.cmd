@rem SPDX-License-Identifier: BSD-3-Clause
@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "VS="
for /f "usebackq tokens=*" %%i in (
  `"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`
) do set "VS=%%i"
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not defined ONPX_CUDA exit /b 1
set "out=..\target\portable-build"
if not exist "%out%" mkdir "%out%"
cl /nologo /utf-8 /std:c++17 /O2 /MT /EHsc /c /DENCODE_ONLY pack.cpp /Fo"%out%\pack.obj" || exit /b 1
"%ONPX_CUDA%\bin\nvcc.exe" -DCOALESCED -O3 -std=c++17 -Xcompiler /utf-8 -Xcompiler /MT --cudart static ^
 -gencode=arch=compute_75,code=[sm_75,compute_75] -gencode=arch=compute_86,code=sm_86 ^
 learn.cu helper.cpp "%out%\pack.obj" "%ONPX_CUDA%\lib\x64\cublas.lib" -o "%out%\onpx-fit.exe" || exit /b 1
dumpbin /dependents "%out%\onpx-fit.exe" "%out%\rust\release\onpx.exe" "%out%\rust\release\examples\portable_demo.exe" "%ONPX_CUDA%\bin\x64\cublas64_13.dll" "%ONPX_CUDA%\bin\x64\cublasLt64_13.dll" > "%out%\imports.txt" || exit /b 1
