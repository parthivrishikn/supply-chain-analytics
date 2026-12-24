import pandas as pd

df = pd.read_excel('chennai_ecommerce_truckload_2024_Forecasting Truck load (1).xlsx')

with open('temp_calcs_out.txt', 'w', encoding='utf-8') as f:
    # Diwali
    df['diwali_volume'] = df['total_volume_cuft'] * 1.25
    truck_capacity = 380
    df['diwali_trucks_required'] = df['diwali_volume'] / truck_capacity
    comp_diwali = pd.DataFrame({
        'Metric': ['Current Trucks', 'Diwali Trucks'],
        'Value': [df['trucks_required'].mean(), df['diwali_trucks_required'].mean()]
    })
    f.write("--- DIWALI ---\n")
    f.write(comp_diwali.to_string() + "\n\n")

    # Rain
    normal_trucks = df[df['rain_event'] == 0]['trucks_required'].mean()
    severe_rain_trucks = df[df['rain_intensity_mm'] > 50]['trucks_required'].mean()
    comp_rain = pd.DataFrame({
        'Metric': ['Normal Trucks', 'Severe Rain Trucks'],
        'Value': [normal_trucks, severe_rain_trucks]
    })
    f.write("--- RAIN ---\n")
    f.write(comp_rain.to_string() + "\n\n")

    # Bike
    shift_vol = df['volume_for_bikes_cuft'] * 0.15
    df['reduced_truck_volume'] = df['volume_for_trucks_cuft'] - shift_vol
    df['post_bike_trucks_required'] = df['reduced_truck_volume'] / truck_capacity
    comp_bike = pd.DataFrame({
        'Metric': ['Current Trucks', 'Optimized Trucks (Bike +15%)'],
        'Value': [df['trucks_required'].mean(), df['post_bike_trucks_required'].mean()]
    })
    f.write("--- BIKE ---\n")
    f.write(comp_bike.to_string() + "\n\n")
