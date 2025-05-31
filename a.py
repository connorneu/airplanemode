import pandas as pd
import matplotlib.pyplot as plt

# Read the input file
df = pd.read_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/Stock_Purchase_Data.csv')

# Convert the Date of Sale to datetime
df['Date of Sale'] = pd.to_datetime(df['Date of Sale'])

# Filter out rows where Date of Sale is not available
df = df[df['Date of Sale'].notna()]

# Plot the stock price over the date of sale
plt.figure(figsize=(10, 6))
plt.plot(df['Date of Sale'], df['Stock Price'], marker='o')
plt.title('Stock Price Over Date of Sale')
plt.xlabel('Date of Sale')
plt.ylabel('Stock Price')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('doData_output.png')


plt.show()
