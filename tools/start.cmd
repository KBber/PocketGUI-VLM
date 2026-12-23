@echo off
setlocal
pushd "%~dp0.." || exit /b 1
if not exist "demo_auto_tap.py" exit /b 2
python -m py_compile demo_auto_tap.py || exit /b 1
popd
exit /b 0
