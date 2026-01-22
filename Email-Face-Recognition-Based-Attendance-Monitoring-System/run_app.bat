@echo off
echo 🚀 Setting up Face Recognition System...
echo 📦 Installing dependencies (this may take a few minutes)...
python -m pip install -r requirements.txt

echo.
echo ✅ Setup Complete!
echo 🎥 Starting Server...
python server.py
pause
