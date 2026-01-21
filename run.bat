@echo off
echo Fraud Suraksha - Startup Utility
echo ==============================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Python is not installed! Please install Python 3.8 or higher.
    pause
    exit /b 1
)

REM Create and activate virtual environment
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
    call .venv\Scripts\activate
    
    echo Installing dependencies...
    pip install --upgrade pip
    pip install wheel setuptools
    
    echo Installing PyAudio...
    pip install pipwin
    pipwin install pyaudio
    
    echo Installing other dependencies...
    pip install -r requirements.txt
    
    echo Checking Vosk model...
    if not exist vosk-model-small-en-us-0.15 (
        echo Downloading Vosk model... This may take a few minutes.
        python -c "import urllib.request; urllib.request.urlretrieve('https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip', 'vosk-model.zip')"
        python -c "import zipfile; zipfile.ZipFile('vosk-model.zip').extractall('.')"
        del vosk-model.zip
    )
) else (
    call .venv\Scripts\activate
)

REM Check for .env file
if not exist .env (
    echo Creating .env file template...
    copy .env.example .env
    echo Please edit the .env file and add your Google API key.
    pause
)

REM Start the application
echo Starting Fraud Suraksha...
streamlit run app.py

pause 