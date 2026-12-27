@echo off
set "report=%LOCALAPPDATA%\Sm120Check\Result.txt"
if exist "%report%" (
    "%SystemRoot%\System32\notepad.exe" "%report%"
) else (
    echo The app closed before it could save a result.
    echo Please share a screenshot of this message in the chat.
    pause
)
