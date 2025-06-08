import pandas as pd
import matplotlib.pyplot as plt

# Read the input file
df = pd.read_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/Stock_Purchase_Data.csv')

# Convert the Date of Purchase and Date of Sale to datetime
df['Date of Purchase'] = pd.to_datetime(df['Date of Purchase'], errors='coerce')
df['Date of Sale'] = pd.to_datetime(df['Date of Sale'], errors='coerce')

# Filter the data to include only the relevant dates
start_date = '2022-01-01'
end_date = '2024-12-31'
df = df[(df['Date of Purchase'] >= start_date) & (df['Date of Sale'] <= end_date)]

# Pivot the data to get the stock prices over time
pivot_df = df.pivot_table(values='Stock Price', index='Date of Purchase', columns='Name')

# Plot the stock prices
pivot_df.plot(kind='line', title='Stock Prices Over Time')

# Save the plot as a CSV file
pivot_df.to_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/doData_Output.csv')
plt.show()
