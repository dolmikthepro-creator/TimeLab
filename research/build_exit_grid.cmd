@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /O2 /fp:strict /LD /EHsc research\exit_grid.cpp /Fo:x64\Release\exit_grid.obj /link /OUT:x64\Release\exit_grid.dll /IMPLIB:x64\Release\exit_grid.lib
