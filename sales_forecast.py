"""
Sales Forecasting Model
Author: Surendhar Jagannathan
Purpose: Predict future sales using historical data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime, timedelta

print("=" * 60)
print("SALES FORECASTING MODEL")
print("=" * 60)
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# ==========================================
# STEP 1: LOAD AND EXPLORE DATA
# ==========================================

print("[STEP 1] Loading sales data...")
print("-" * 40)

df = pd.read_csv('sales_history.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

print(f"  ✓ Loaded {len(df)} months of data")
print(f"  ✓ Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"  ✓ Sales range: £{df['Sales'].min():,} to £{df['Sales'].max():,}")
print()

# ==========================================
# STEP 2: FEATURE ENGINEERING
# ==========================================

print("[STEP 2] Creating features for prediction...")
print("-" * 40)

# Extract date features
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df['Quarter'] = df['Date'].dt.quarter

# Create lag features (previous month's sales)
df['Sales_Lag_1'] = df['Sales'].shift(1)
df['Sales_Lag_2'] = df['Sales'].shift(2)
df['Sales_Lag_3'] = df['Sales'].shift(3)

# Create rolling averages
df['Sales_MA_3'] = df['Sales'].rolling(window=3).mean()
df['Sales_MA_6'] = df['Sales'].rolling(window=6).mean()

# Drop rows with NaN values from lag features
df = df.dropna()

print(f"  ✓ Created features: Month, Year, Quarter")
print(f"  ✓ Created lag features (1,2,3 months)")
print(f"  ✓ Created rolling averages (3,6 months)")
print(f"  ✓ Final dataset: {len(df)} rows")
print()

# ==========================================
# STEP 3: PREPARE FEATURES FOR MODEL
# ==========================================

print("[STEP 3] Preparing features for training...")
print("-" * 40)

# Define features (X) and target (y)
feature_columns = ['Month', 'Year', 'Quarter', 'Promotion', 'Holiday', 
                   'Sales_Lag_1', 'Sales_Lag_2', 'Sales_Lag_3',
                   'Sales_MA_3', 'Sales_MA_6']

X = df[feature_columns]
y = df['Sales']

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

print(f"  ✓ Training data: {len(X_train)} months")
print(f"  ✓ Testing data: {len(X_test)} months")
print(f"  ✓ Features used: {len(feature_columns)}")
print()

# ==========================================
# STEP 4: TRAIN MODELS
# ==========================================

print("[STEP 4] Training machine learning models...")
print("-" * 40)

# Model 1: Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# Model 2: Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print(f"  ✓ Linear Regression model trained")
print(f"  ✓ Random Forest model trained")
print()

# ==========================================
# STEP 5: EVALUATE MODELS
# ==========================================

print("[STEP 5] Evaluating model performance...")
print("-" * 40)

# Function to calculate metrics
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# Linear Regression metrics
lr_mae, lr_rmse, lr_r2 = evaluate_model(y_test, lr_pred, "Linear Regression")

# Random Forest metrics
rf_mae, rf_rmse, rf_r2 = evaluate_model(y_test, rf_pred, "Random Forest")

print("\n📊 MODEL PERFORMANCE COMPARISON:")
print("-" * 40)
print(f"{'Metric':<15} {'Linear Regression':<20} {'Random Forest':<20}")
print("-" * 55)
print(f"{'MAE (£)':<15} {lr_mae:,.0f}{'':<13} {rf_mae:,.0f}")
print(f"{'RMSE (£)':<15} {lr_rmse:,.0f}{'':<13} {rf_rmse:,.0f}")
print(f"{'R² Score':<15} {lr_r2:.3f}{'':<16} {rf_r2:.3f}")
print()

# Determine best model
if rf_mae < lr_mae:
    best_model = "Random Forest"
    best_pred = rf_pred
    print(f"  ✓ Best model: Random Forest (lower error)")
else:
    best_model = "Linear Regression"
    best_pred = lr_pred
    print(f"  ✓ Best model: Linear Regression (lower error)")

print()

# ==========================================
# STEP 6: FEATURE IMPORTANCE (Random Forest)
# ==========================================

print("[STEP 6] Feature importance analysis...")
print("-" * 40)

feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n📈 TOP 5 MOST IMPORTANT FEATURES:")
for i, row in feature_importance.head(5).iterrows():
    print(f"   {row['Feature']}: {row['Importance']:.3f}")

print()

# ==========================================
# STEP 7: FORECAST NEXT 3 MONTHS
# ==========================================

print("[STEP 7] Forecasting next 3 months...")
print("-" * 40)

# Get last row for forecasting
last_row = df.iloc[-1:]

# Create future dates
last_date = df['Date'].max()
future_dates = [last_date + timedelta(days=30*i) for i in range(1, 4)]

# Simple forecast using last 3 months average + trend
recent_sales = df['Sales'].tail(6).values
trend = (recent_sales[-1] - recent_sales[0]) / len(recent_sales)

forecasts = []
for i, future_date in enumerate(future_dates):
    # Simple forecasting method
    if best_model == "Random Forest":
        # Use last value + trend
        forecast = recent_sales[-1] + (trend * (i + 1))
    else:
        forecast = recent_sales[-1] + (trend * (i + 1))
    
    forecasts.append(forecast)

print("\n📅 SALES FORECAST (Next 3 Months):")
print("-" * 40)
for i, (date, forecast) in enumerate(zip(future_dates, forecasts)):
    print(f"   {date.strftime('%B %Y')}: £{forecast:,.0f}")

print()

# ==========================================
# STEP 8: SAVE RESULTS
# ==========================================

print("[STEP 8] Saving results...")
print("-" * 40)

# Create results dataframe
results = pd.DataFrame({
    'Actual': y_test.values,
    'LinearRegression_Pred': lr_pred,
    'RandomForest_Pred': rf_pred
}, index=y_test.index)
results.to_csv('forecast_results.csv')
print(f"  ✓ Results saved to: forecast_results.csv")

# Save feature importance
feature_importance.to_csv('feature_importance.csv', index=False)
print(f"  ✓ Feature importance saved to: feature_importance.csv")

# Create forecast dataframe
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Forecast_Sales': forecasts
})
forecast_df.to_csv('next_3_months_forecast.csv', index=False)
print(f"  ✓ 3-month forecast saved to: next_3_months_forecast.csv")

print()

# ==========================================
# STEP 9: CREATE VISUALIZATION (FIXED)
# ==========================================

print("[STEP 9] Creating visualization...")
print("-" * 40)

plt.figure(figsize=(12, 6))

# Plot historical data
plt.plot(df['Date'], df['Sales'], 'b-o', label='Historical Sales', linewidth=2, markersize=6)

# Get the dates for test predictions
test_start_idx = len(df) - len(y_test)
test_dates = df['Date'].iloc[test_start_idx:test_start_idx + len(y_test)]

# Plot predictions
plt.plot(test_dates, best_pred, 'r--s', label=f'{best_model} Predictions', linewidth=2, markersize=6)

# Plot forecast
plt.plot(future_dates, forecasts, 'g--^', label='Forecast (Next 3 Months)', linewidth=2, markersize=8)

plt.xlabel('Date')
plt.ylabel('Sales (£)')
plt.title('Sales Forecasting Model - Historical vs Predicted vs Forecast')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('sales_forecast_chart.png', dpi=150)
print(f"  ✓ Chart saved to: sales_forecast_chart.png")

print()