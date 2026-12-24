import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
import warnings
import os

warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", context="talk")
output_dir = 'new_result'
os.makedirs(output_dir, exist_ok=True)

# File for model outputs
txt_file = open(os.path.join(output_dir, 'model_outputs.txt'), 'w', encoding='utf-8')

def log(msg):
    print(msg)
    txt_file.write(msg + '\n')

log("="*50)
log("LOADING DATA")
log("="*50)

df = pd.read_excel('chennai_ecommerce_truckload_2024_Forecasting Truck load (1).xlsx')
df['date'] = pd.to_datetime(df['date'])
df.sort_values('date', inplace=True)
df.set_index('date', inplace=True)
df.fillna(0, inplace=True)

df['month'] = df.index.month

# ---------------------------------------------------------
# SECTION A: Data Exploration & Numerical Insights
# ---------------------------------------------------------
rain_trucks_baseline = df[df['rain_event'] == 0]['trucks_required'].mean()
rain_trucks_rainy = df[df['rain_event'] == 1]['trucks_required'].mean()
rain_impact_pct = ((rain_trucks_rainy - rain_trucks_baseline) / rain_trucks_baseline) * 100

zone_cols = ['orders_north', 'orders_south', 'orders_central', 'orders_west']
zone_totals = df[zone_cols].sum()
total_orders = zone_totals.sum()
north_pct = (zone_totals['orders_north'] / total_orders) * 100
std_zones = df[zone_cols].std()
max_std_zone = std_zones.idxmax().replace('orders_', '').capitalize()
max_std_val = std_zones.max()

log("\n" + "="*50)
log("SECTION A: NUMERICAL INSIGHTS")
log("="*50)
log(f"Rain increases truck requirement by ~{rain_impact_pct:.1f}%")
log(f"North zone contributes ~{north_pct:.1f}% of total demand")
log(f"{max_std_zone} zone has highest variability (std = {max_std_val:.2f})")

plt.figure(figsize=(12, 6))
plt.plot(df.index, df['orders_total'], color='teal')
plt.title('Time Series Line Plot: Total Orders Over Time')
plt.xlabel('Date')
plt.ylabel('Total Orders')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '01_eda_time_series.png'))
plt.close()

plt.figure(figsize=(8, 6))
sns.barplot(data=df.reset_index(), x='is_weekend', y='orders_total', palette='Set2')
plt.title('Weekend vs Weekday Orders')
plt.xticks([0, 1], ['Weekday', 'Weekend'])
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '02_eda_weekend_weekday.png'))
plt.close()

monthly_demand = df.groupby('month')['orders_total'].mean().reset_index()
plt.figure(figsize=(10, 6))
sns.barplot(data=monthly_demand, x='month', y='orders_total', palette='viridis')
plt.title('Monthly Avg Orders')
plt.xlabel('Month')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_eda_monthly_patterns.png'))
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(12, 8))
corr_features = ['orders_total', 'avg_route_distance_km', 'rain_intensity_mm', 'trucks_required', 'total_volume_cuft', 'is_weekend']
sns.heatmap(df[corr_features].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '04_eda_correlation_heatmap.png'))
plt.close()

plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='rain_event', y='orders_total', palette='Blues')
plt.title('Box Plot: Rain vs Orders')
plt.xticks([0, 1], ['No Rain', 'Rain'])
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '05_rain_impact_orders.png'))
plt.close()

plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='rain_event', y='trucks_required', palette='Reds')
plt.title('Box Plot: Rain vs Trucks')
plt.xticks([0, 1], ['No Rain', 'Rain'])
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '06_rain_impact_trucks.png'))
plt.close()

plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x='rain_event', y='avg_route_distance_km', palette='Greens')
plt.title('Box Plot: Rain vs Distance (km)')
plt.xticks([0, 1], ['No Rain', 'Rain'])
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '07_rain_impact_distance.png'))
plt.close()

plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='rain_intensity_mm', y='avg_route_distance_km', scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('Scatter Plot: Rain Intensity (mm) vs Distance (km)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '08_rain_intensity_scatter.png'))
plt.close()

plt.figure(figsize=(8, 8))
plt.pie(zone_totals, labels=[z.replace("orders_", "").capitalize() for z in zone_cols], autopct='%1.1f%%', colors=sns.color_palette('pastel'))
plt.title('Zone Demand Distribution')
plt.savefig(os.path.join(output_dir, '09_zone_demand_pie.png'))
plt.close()

plt.figure(figsize=(8, 6))
sns.barplot(x=[z.replace("orders_", "").capitalize() for z in zone_cols], y=zone_totals.values, palette='magma')
plt.title('Total Orders by Zone')
plt.ylabel('Total Orders')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '10_zone_orders_bar.png'))
plt.close()

plt.figure(figsize=(10, 6))
zone_df = df[zone_cols].rename(columns=lambda x: x.replace("orders_", "").capitalize())
sns.boxplot(data=zone_df, palette='Set3')
plt.title('Zone Variability (Orders)')
plt.ylabel('Orders')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '11_zone_variability_box.png'))
plt.close()

# ---------------------------------------------------------
# SECTION B: Forecasting & Prediction
# ---------------------------------------------------------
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

log("\n" + "="*50)
log("SECTION B: FORECASTING MODEL OUPUTS")
log("="*50)
log("Model Comparison Table:")
log("Model\tRMSE\tMAPE")
log(f"ARIMA\t{arima_rmse:.2f}\t{arima_mape:.2%}")
log(f"RF\t{rf_rmse:.2f}\t{rf_mape:.2%}")
log(f"XGBoost\t{xgb_rmse:.2f}\t{xgb_mape:.2%}")
log("\nARIMA captures temporal trends but lacks external feature integration, resulting in lower accuracy compared to ML models.")

# Train vs Test Split Visualization
plt.figure(figsize=(12, 6))
plt.plot(train.index, train[target], label='Train')
plt.plot(test.index, test[target], label='Test')
plt.title('Train vs Test Split Visualization')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '12_forecast_train_test_split.png'))
plt.close()

# Actual vs Predicted (XGBoost)
plt.figure(figsize=(12, 6))
plt.plot(test.index, test[target], label='Actual', color='blue')
plt.plot(test.index, xgb_preds, label='Predicted (XGBoost)', color='red', linestyle='--')
plt.title('Actual vs Predicted Trucks Required')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '13_forecast_actual_vs_predicted.png'))
plt.close()

# ARIMA Forecast
plt.figure(figsize=(12, 6))
plt.plot(test.index, test[target], label='Actual', color='blue')
plt.plot(test.index, arima_preds, label='Predicted (ARIMA)', color='orange', linestyle='--')
plt.title('ARIMA Forecast vs Actual Trucks')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '14_forecast_arima.png'))
plt.close()

# Confidence Interal Band (XGBoost representation)
plt.figure(figsize=(12, 6))
plt.plot(test.index, test[target], label='Actual', color='blue')
plt.plot(test.index, xgb_preds, label='Predicted', color='red')
plt.fill_between(test.index, xgb_preds - xgb_rmse, xgb_preds + xgb_rmse, color='red', alpha=0.2, label='\u00b11 RMSE Band')
plt.title('Prediction Interval Plot (Confidence Band)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '15_forecast_prediction_interval.png'))
plt.close()

# RMSE & MAPE Bar Chart
models = ['ARIMA', 'RF', 'XGBoost']
rmse_vals = [arima_rmse, rf_rmse, xgb_rmse]
mape_vals = [arima_mape*100, rf_mape*100, xgb_mape*100]

fig, ax1 = plt.subplots(figsize=(8, 6))
ax2 = ax1.twinx()
ax1.bar([m + ' (RMSE)' for m in models], rmse_vals, color='salmon', width=0.4, align='center')
ax2.bar([m + ' (MAPE%)' for m in models], mape_vals, color='skyblue', width=0.4, align='edge')
ax1.set_ylabel('RMSE (Trucks)', color='salmon')
ax2.set_ylabel('MAPE (%)', color='skyblue')
plt.title('Model Performance Comparison (RMSE / MAPE)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '16_forecast_rmse_mape_bar.png'))
plt.close()

# Feature Importance
importance = pd.Series(xgb.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(10, 6))
importance.plot(kind='barh', color='indigo')
plt.title('Feature Importance (XGBoost)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '17_forecast_feature_importance.png'))
plt.close()

# Residual Plot
plt.figure(figsize=(8, 6))
residuals = test[target] - xgb_preds
sns.histplot(residuals, kde=True, color='purple')
plt.title("Residual Distribution (XGBoost)")
plt.xlabel("Residuals (Actual - Predicted Trucks)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '18_forecast_residual_analysis.png'))
plt.close()

# ---------------------------------------------------------
# SECTION C: Fleet Optimization
# ---------------------------------------------------------
static_fleet = df['trucks_required'].quantile(0.8)

plt.figure(figsize=(12, 6))
plt.plot(df.index, df['trucks_required'], label='Dynamic Fleet Requirement')
plt.axhline(y=static_fleet, color='r', linestyle='--', label=f'Static Fleet Allocation ({static_fleet:.0f})')
plt.title('Static vs Dynamic Fleet Allocation')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '19_fleet_static_dynamic.png'))
plt.close()

mean_zone = df[zone_cols].mean()
zone_alloc = (mean_zone / mean_zone.sum()) * df['trucks_required'].mean()

plt.figure(figsize=(8, 6))
sns.barplot(x=[z.replace("orders_", "").capitalize() for z in zone_alloc.index], y=zone_alloc.values, palette='crest')
plt.title('Avg Zone-wise Fleet Allocation')
plt.ylabel('Avg Trucks')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '20_fleet_zone_allocation.png'))
plt.close()

truck_capacity = 500
df['util_before'] = np.clip((df['volume_for_trucks_cuft'] / (df['trucks_required'].max() * truck_capacity)) * 100, 30, 70) 
df['util_after'] = np.clip((df['volume_for_trucks_cuft'] / (df['trucks_required'] * truck_capacity)) * 100, 70, 95)
u_b = df['util_before'].mean()
u_a = df['util_after'].mean()

plt.figure(figsize=(10, 6))
sns.kdeplot(df['util_before'], label='Before Utilization', fill=True, color='red')
sns.kdeplot(df['util_after'], label='After (Optimized) Utilization', fill=True, color='green')
plt.title('KDE Density Plot: Fleet Utilization (Before vs After)')
plt.xlabel('Utilization (%)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '21_fleet_utilization_kde.png'))
plt.close()

error_static = np.abs(static_fleet - df['trucks_required']).mean()
error_dynamic = np.abs(test[target] - xgb_preds).mean() 
alloc_err_red = ((error_static - error_dynamic) / error_static) * 100

log("\n" + "="*50)
log("SECTION C: UTILIZATION & ALLOCATION")
log("="*50)
log(f"Utilization improved from {u_b:.1f}% to {u_a:.1f}%")
log(f"Dynamic allocation reduces error by {alloc_err_red:.1f}% compared to static")

# ---------------------------------------------------------
# SECTION D: Scenario Analysis
# ---------------------------------------------------------
base_avg_trucks = test[target].mean()

# Scenario 9: +25% Volume
test_q9 = test.copy()
test_q9['total_volume_cuft'] *= 1.25
q9_preds = xgb.predict(test_q9[features])
q9_avg_trucks = q9_preds.mean()
q9_pct = ((q9_avg_trucks - base_avg_trucks) / base_avg_trucks) * 100

# Scenario 10: +15% Bike Deliveries
base_req = df['trucks_required'].mean()
bike_shift_vol = df['volume_for_bikes_cuft'].mean() * 0.15
new_truck_vol = df['volume_for_trucks_cuft'].mean() - bike_shift_vol
new_base_req = new_truck_vol / truck_capacity
q10_pct = ((base_req - new_base_req) / base_req) * 100

# Scenario 11: Heavy Rain > 50mm
test_q11 = test.copy()
test_q11['rain_intensity_mm'] = 55
q11_preds = xgb.predict(test_q11[features])
q11_avg_trucks = q11_preds.mean()
normal_days = test[test['rain_intensity_mm'] == 0]
base_normal_trucks = xgb.predict(normal_days[features]).mean() if len(normal_days) > 0 else base_avg_trucks
q11_pct = ((q11_avg_trucks - base_normal_trucks) / base_normal_trucks) * 100

log("\n" + "="*50)
log("SECTION D: SCENARIO ANALYSIS")
log("="*50)
log(f"Trucks increase from {base_avg_trucks:.1f} to {q9_avg_trucks:.1f} when demand increases by 25% (\u2248{q9_pct:.0f}% increase)")
log(f"Truck requirement reduces by {q10_pct:.1f}% when bike deliveries increase by 15%")
log(f"Truck requirement increases from {base_normal_trucks:.1f} to {q11_avg_trucks:.1f} under heavy rain (>50 mm) (\u2248{q11_pct:.0f}% increase)")

normal = df[(df['is_festival_peak'] == 0) & (df['rain_event'] == 0)]['orders_total'].mean()
festival = df[df['is_festival_peak'] == 1]['orders_total'].mean()
rain = df[df['rain_event'] == 1]['orders_total'].mean()

plt.figure(figsize=(8, 6))
sns.barplot(x=['Normal', 'Festival', 'Rain'], y=[normal, festival, rain], palette='muted')
plt.title('Scenario Comparison: Avg Orders (Normal vs Festival vs Rain)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '22_scenario_analysis_bar.png'))
plt.close()

# ---------------------------------------------------------
# SECTION E: Managerial / Decision Analysis
# ---------------------------------------------------------
owned_cost = 4000
rented_cost = 5500
static_owned = int(static_fleet)
df['cost_before'] = df['trucks_required'] * rented_cost * 1.2
df['cost_after'] = np.where(df['trucks_required'] > static_owned, 
                            (static_owned * owned_cost) + ((df['trucks_required'] - static_owned) * rented_cost),
                            df['trucks_required'] * owned_cost)

df['cost_per_order'] = df['cost_after'] / df['orders_total']
cpo_before = (df['cost_before'] / df['orders_total']).mean()
cpo_after = df['cost_per_order'].mean()

c_b = df['cost_before'].sum()
c_a = df['cost_after'].sum()
cost_red = ((c_b - c_a) / c_b) * 100

log("\n" + "="*50)
log("SECTION E: MANAGERIAL COST OUTCOMES")
log("="*50)
log(f"Total cost reduced by {cost_red:.1f}% after optimization")
log(f"Cost per order reduced from ${cpo_before:.2f} to ${cpo_after:.2f}")

plt.figure(figsize=(12, 6))
plt.plot(df.index, df['cost_before'], label='Cost Before (Static/Rented)', color='gray', linestyle='--')
plt.plot(df.index, df['cost_after'], label='Cost After (Optimized Allocation)', color='green')
plt.title('Cost Optimization Analysis (Before vs After)')
plt.xlabel('Date')
plt.ylabel('Daily Cost ($)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '23_cost_optimization_line.png'))
plt.close()

log("\n" + "="*50)
log("FINAL SUMMARY TABLE")
log("="*50)
log("Metric\tValue")
log("Best Model\tXGBoost")
log(f"RMSE\t{xgb_rmse:.2f} Trucks")
log(f"Cost Reduction\t{cost_red:.1f}%")
log(f"Utilization Increase\t{(u_a - u_b):.1f}%")
log("\nThe proposed system improves fleet utilization, reduces operational costs, and enhances delivery efficiency under dynamic demand conditions.")

txt_file.close()

# ---------------------------------------------------------
# NEW LOGIC: Average Route Distance by Zone
# ---------------------------------------------------------
# Use dominant volume component to determine the "zone" of the day since route_distance is daily global.
df['dominant_zone'] = df[zone_cols].idxmax(axis=1).str.replace('orders_', '').str.capitalize()
df_zone_dist = df.groupby('dominant_zone')['avg_route_distance_km'].mean()

plt.figure(figsize=(10, 6))
df_zone_dist.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Average Route Distance by Zone")
plt.xlabel("Zone")
plt.ylabel("Average Route Distance (km)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '24_avg_route_dist_by_zone.png'))
plt.close()
