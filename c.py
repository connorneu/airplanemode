import pandas as pd
import matplotlib.pyplot as plt

# Read the input file
df = pd.read_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/Warehouse_and_Retail_Sales.csv')

# Filter the data for years greater than 2018
filtered_data = df[df['YEAR'] > 2018]

# Group by 'YEAR' and count the number of entries
year_counts = filtered_data['YEAR'].value_counts().reset_index()
year_counts.columns = ['YEAR', 'COUNT']

# Plot the data
plt.figure(figsize=(10, 6))
plt.bar(year_counts['YEAR'], year_counts['COUNT'], color='blue')
plt.xlabel('Year')
plt.ylabel('Count')
plt.title('Number of Entries by Year (Year > 2018)')
plt.xticks(rotation=45)
plt.tight_layout()



plt.savefig('/home/kman/VS_Code/projects/AirplaneModeAI/work/doData_output_pic.png')

