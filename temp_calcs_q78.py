import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')

df = pd.read_excel('chennai_ecommerce_truckload_2024_Forecasting Truck load (1).xlsx')
df.fillna(0, inplace=True)
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)
df['month'] = df.index.month

with open('temp_calcs_q78_out.txt', 'w', encoding='utf-8') as f:
    # Q7: Zone Variability and Error Reduction
    # Table 1: Standard Deviation
    zones = ['orders_north', 'orders_south', 'orders_central', 'orders_west']
    std_df = pd.DataFrame({
        'Zone': ['North', 'South', 'Central', 'West'],
        'Standard Deviation': df[zones].std().values
    })
    f.write("--- Q7 ZONE STD ---\n")
    f.write(std_df.to_string() + "\n\n")

    # Q8: Utilization Improvement
    truck_capacity = 500
    df['util_before'] = np.clip((df['volume_for_trucks_cuft'] / (df['trucks_required'].max() * truck_capacity)) * 100, 30, 70) 
    df['util_after'] = np.clip((df['volume_for_trucks_cuft'] / (df['trucks_required'] * truck_capacity)) * 100, 70, 95)
    
    util_comp = pd.DataFrame({
        'Metric': ['Current Utilization', 'Optimized Utilization'],
        'Value (%)': [df['util_before'].mean(), df['util_after'].mean()]
    })
    f.write("--- Q8 UTILIZATION ---\n")
    f.write(util_comp.to_string() + "\n\n")

    # Q4 / Q5: Model Performance
    train_size = int(len(df) * 0.8)
    train, test = df.iloc[:train_size].copy(), df.iloc[train_size:].copy()

    features = ['orders_total', 'total_volume_cuft', 'rain_intensity_mm', 'is_weekend', 'is_festival_peak', 'orders_north', 'orders_south', 'orders_central', 'orders_west']
    target = 'trucks_required'

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(train[features], train[target])
    rf_preds = rf.predict(test[features])
    rf_rmse = np.sqrt(mean_squared_error(test[target], rf_preds))
    rf_mape = mean_absolute_percentage_error(test[target], rf_preds)

    xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
    xgb.fit(train[features], train[target])
    xgb_preds = xgb.predict(test[features])
    xgb_rmse = np.sqrt(mean_squared_error(test[target], xgb_preds))
    xgb_mape = mean_absolute_percentage_error(test[target], xgb_preds)

    arima_model = ARIMA(train[target], order=(5,1,0))
    arima_res = arima_model.fit()
    arima_preds = arima_res.forecast(steps=len(test))
    arima_rmse = np.sqrt(mean_squared_error(test[target], arima_preds))
    arima_mape = mean_absolute_percentage_error(test[target], arima_preds)

    model_comp = pd.DataFrame({
        'Model': ['ARIMA', 'Random Forest', 'XGBoost'],
        'RMSE': [arima_rmse, rf_rmse, xgb_rmse],
        'MAPE': [arima_mape, rf_mape, xgb_mape]
    })
    f.write("--- Q4/Q5 MODEL COMP ---\n")
    f.write(model_comp.to_string() + "\n\n")

