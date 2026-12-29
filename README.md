# House Price Prediction System

A machine learning project for **Machine Learning Fundamentals using Python** that estimates residential property prices based on area, number of bedrooms, property age, and location.

## Project Structure

- `data/house_prices.csv` — Property dataset (`Area (sq ft)`, `Bedrooms`, `Age (years)`, `Location`, `Price (INR)`, `Price per sq ft (INR)`)
- `model/train_model.py` — Data loading, cleaning, encoding, scaling, train-test split, Multiple Linear Regression training, and evaluation (`MAE`, `R-squared`)
- `app.py` — Flask web application for estimating house prices on localhost
- `run_server.ps1` — PowerShell script to train the model and start the local server

## How to Run

1. Clone the repository:
   ```powershell
   git clone https://github.com/sudeshnasamanta9/House_Price_Prediction_System.git
   cd House_Price_Prediction_System
   ```

2. Run the server (Windows PowerShell):
   ```powershell
   .\run_server.ps1
   ```

3. Open `http://127.0.0.1:5000` in your browser.

To run only the training and evaluation script:
```powershell
python model\train_model.py
```

## Model Choice

We used **Multiple Linear Regression** (`sklearn.linear_model.LinearRegression`) because:
- The target variable (`Price (INR)`) is continuous and depends on multiple input features (`Area`, `Bedrooms`, `Age`, `Location`).
- With a small tabular dataset, linear regression is easy to interpret (each feature has a direct weight) and avoids overfitting compared to complex models like Decision Trees or Random Forests.
- `Price per sq ft (INR)` is excluded from the input features because it is calculated directly from the target price (`Price / Area`), which would cause data leakage.
