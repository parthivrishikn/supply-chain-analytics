import pandas as pd

df = pd.read_excel('chennai_ecommerce_truckload_2024_Forecasting Truck load (1).xlsx')
with open('explore_utf8.txt', 'w', encoding='utf-8') as f:
    f.write("Columns:\n")
    for col in df.columns:
        f.write(col + "\n")
    f.write("\nFirst row:\n")
    f.write(str(df.iloc[0].to_dict()))
