@echo off
echo ====================================
echo  Disease Prediction System Launcher
echo ====================================
echo.

echo [1/3] Installing required libraries...
pip install -r requirements.txt
echo.

echo [2/3] Generating data and training models...
python src/generate_data.py
python src/train.py
echo.

echo [3/3] Starting the web application...
echo Open your browser and go to: http://127.0.0.1:5000
echo.
python app.py

pause
