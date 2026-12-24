import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set aesthetic style
sns.set_theme(style="whitegrid", context="talk")

# Load data
df = pd.read_excel('chennai_ecommerce_truckload_2024_Forecasting Truck load (1).xlsx')

result_dir = 'result'
os.makedirs(result_dir, exist_ok=True)

# 1. Rain vs orders
plt.figure(figsize=(10, 6))
sns.scatterplot(x='rain_intensity_mm', y='orders_total', hue='rain_event', data=df, palette='viridis', alpha=0.7)
sns.regplot(x='rain_intensity_mm', y='orders_total', data=df, scatter=False, color='red', line_kws={"linestyle":"--"})
plt.title('Impact of Rain Intensity on Total Orders', fontsize=16, fontweight='bold')
plt.xlabel('Rain Intensity (mm)')
plt.ylabel('Total Orders')
plt.tight_layout()
plt.savefig(os.path.join(result_dir, '16_rain_vs_orders.png'), dpi=300)
plt.close()

# 2. Rain vs distance
plt.figure(figsize=(10, 6))
sns.scatterplot(x='rain_intensity_mm', y='avg_route_distance_km', hue='rain_event', data=df, palette='magma', alpha=0.7)
sns.regplot(x='rain_intensity_mm', y='avg_route_distance_km', data=df, scatter=False, color='blue', line_kws={"linestyle":"--"})
plt.title('Impact of Rain Intensity on Average Route Distance', fontsize=16, fontweight='bold')
plt.xlabel('Rain Intensity (mm)')
plt.ylabel('Average Route Distance (km)')
plt.tight_layout()
plt.savefig(os.path.join(result_dir, '17_rain_vs_distance.png'), dpi=300)
plt.close()

# 3. Zone vs distance
# Since we have orders by zone and overall route distance, we can show correlations
# or scatter plots for each zone. We will do a pairplot/multiple scatter for each zone vs distance.
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
zones = ['orders_north', 'orders_south', 'orders_central', 'orders_west']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for ax, zone, color in zip(axes.flatten(), zones, colors):
    sns.scatterplot(x=zone, y='avg_route_distance_km', data=df, ax=ax, color=color, alpha=0.6)
    sns.regplot(x=zone, y='avg_route_distance_km', data=df, ax=ax, scatter=False, color='black', line_kws={"linestyle":"--"})
    ax.set_title(f'{zone.replace("orders_", "").capitalize()} Zone Orders vs Distance', fontsize=12)
    ax.set_xlabel(f'{zone.replace("orders_", "").capitalize()} Orders')
    ax.set_ylabel('Average Route Distance (km)')

plt.suptitle('Zonal Orders Impact on Route Distance', fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(result_dir, '18_zone_vs_distance.png'), dpi=300, bbox_inches='tight')
plt.close()

# 4. Zone variability
# Create a boxplot of the orders for each zone
zone_data = df[['orders_north', 'orders_south', 'orders_central', 'orders_west']].rename(
    columns=lambda x: x.replace('orders_', '').capitalize()
)

plt.figure(figsize=(10, 6))
sns.boxplot(data=zone_data, palette='Set2')
sns.stripplot(data=zone_data, color=".25", alpha=0.3, jitter=True)
plt.title('Order Variability Across Zones', fontsize=16, fontweight='bold')
plt.xlabel('Zone')
plt.ylabel('Number of Orders')
plt.tight_layout()
plt.savefig(os.path.join(result_dir, '19_zone_variability.png'), dpi=300)
plt.close()

print("Graphs generated successfully.")
