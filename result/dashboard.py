import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.cluster import KMeans
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
import os
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
os.makedirs('result', exist_ok=True)

print("Loading data...")
df = pd.read_excel('chennai_ecommerce_truckload_2024_Forecasting Truck load (1).xlsx')
df['date'] = pd.to_datetime(df['date'])
df.sort_values('date', inplace=True)
df.set_index('date', inplace=True)
df.fillna(0, inplace=True)

# -------------------------------------------------------------
# 15. Dashboard & Visualization
# -------------------------------------------------------------
print("Dashboard & Visualization...")
fig = plt.figure(figsize=(20, 15))
gs = fig.add_gridspec(3, 2)

# Top Left: Fleet Utilization
ax1 = fig.add_subplot(gs[0, 0])
static_fleet_size = df['trucks_required'].quantile(0.8)
ax1.plot(df.index, df['trucks_required'], label='Dynamic Demand')
ax1.axhline(y=static_fleet_size, color='r', linestyle='--', label='Static Fleet')
ax1.set_title('Fleet Utilization')
ax1.legend()

# Top Right: Cost Optimization
ax2 = fig.add_subplot(gs[0, 1])
owned_cost_per_truck = 4000
rented_cost_per_truck = 5500
static_owned = 5
cost_all_rented = df['trucks_required'] * rented_cost_per_truck
cost_hybrid = np.where(df['trucks_required'] > static_owned, 
                       (static_owned * owned_cost_per_truck) + ((df['trucks_required'] - static_owned) * rented_cost_per_truck),
                       static_owned * owned_cost_per_truck)
ax2.plot(df.index, cost_all_rented, label='All Rented')
ax2.plot(df.index, cost_hybrid, label='Hybrid Fleet')
ax2.set_title('Cost Impact of Fleet Optimization')
ax2.legend()

# Middle Left: Demand distribution by zone
ax3 = fig.add_subplot(gs[1, 0])
zone_totals = df[['orders_north', 'orders_south', 'orders_central', 'orders_west']].sum()
ax3.pie(zone_totals, labels=zone_totals.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'))
ax3.set_title('Demand Distribution by Zone')

# Middle Right: Factor Impact
ax4 = fig.add_subplot(gs[1, 1])
sns.boxplot(data=df, x='is_festival_peak', y='trucks_required', ax=ax4, palette='Set2')
ax4.set_title('Festival Impact on Truck Needs')

# Bottom Full: Overall Demand Timeseries
ax5 = fig.add_subplot(gs[2, :])
ax5.plot(df.index, df['orders_total'], color='teal', label='Total Orders')
ax5.set_title('Total Demand KPI over Time')
ax5.legend()

plt.tight_layout()
plt.savefig('result/15_dashboard.png')
plt.close()
print("Dashboard generated.")
