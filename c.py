# Read the input file
import pandas as pd

# Define a function to filter the data
def filter_data(df):
    # Select the Time Period column
    time_period = df['Time Period']
    
    # Filter the data
    df = df[~time_period.str.contains('\d{4}/\d{2}', regex=False, case=False, na=False).any()]
    
    # Reset the index to get the Time Period column back
    df = df.reset_index()
    
    # Select the Unique ID and Indicator ID columns
    result = df[['Unique ID', 'Indicator ID', 'Name', 'Measure',
                   'Geo Type Name', 'Geo Join ID', 'Geo Place Name', 'Time Period', 'Start_Date', 'Data Value', 'Message']]
    
    return result

# Read the input file
data = """|    | Unique ID | Indicator ID | Name | Measure                              | Measure Info         | Geo Type Name   |   Geo Join ID | Geo Place Name                | Time Period         | Start_Date   |   Data Value |   Message |
|---:|------------:|---------------:|:----|:-------------------------------------|:---------------------|:----------------|--------------:|:------------------------------|:--------------------|:-------------|-------------:|----------:|
|  1 |           1 |              1 | Boiler Emissions- Total SO2 Emissions               | Number per km2                       | number               | UHF42           |             1 | Southeast Queens              | 2015                | 01/01/2015   |            1 |         1 |
|  2 |           1 |              1 | Fine particles (PM 2.5)                             | Mean                                 | mcg/m3               | UHF34           |             1 | Bensonhurst - Bay Ridge       | Annual Average 2012 | 12/01/2011   |            1 |         1 |
|  3 |           1 |              1 | Nitrogen dioxide (NO2)                              | Estimated annual rate (under age 18) | ppb                  | Borough         |             1 | Rockaways                     | Summer 2022         | 06/01/2022   |            1 |         1 |
|  4 |           1 |              1 | Asthma emergency department visits due to PM2.5     | Million miles                        | per 100,000 children | CD              |             1 | Coney Island - Sheepshead Bay | Summer 2012         | 06/01/2012   |            1 |         1 |
|  5 |           1 |              1 | Annual vehicle miles traveled                       | Estimated annual rate (age 18+)      | per square mile      | CD              |             1 | Williamsburg - Bushwick       | Summer 2013         | 06/01/2013   |            1 |         1 |
|  6 |           1 |              1 | Respiratory hospitalizations due to PM2.5 (age 20+) | Estimated annual rate                | per 100,000 adults   | CD              |             1 | Bayside - Little Neck         | Summer 2021         | 06/01/2021   |            1 |         1 |
|  7 |           1 |              1 | Ozone (O3) | Estimated annual rate (under age 18) | per 100,000 adults   | CD              |             1 | Pelham - Throgs Neck          | Annual Average 2013 | 12/01/2012   |            1 |         1 |"""
    
# Read the data from the CSV file
df = pd.read_csv(data)

# Filter the data
result = filter_data(df)
print(result)
