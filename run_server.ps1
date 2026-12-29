$ErrorActionPreference = "Stop"

Write-Host "Checking Python dependencies..."
python -c "import pandas, sklearn, flask, joblib" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing required packages..."
    pip install -r requirements.txt
}

Write-Host "Training Multiple Linear Regression model..."
python model\train_model.py

Write-Host "Starting server at http://127.0.0.1:5000 ..."
python app.py
