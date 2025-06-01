import pandas as pd

# Read the input file
df = pd.read_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/Soccer players.csv')

# Calculate the relationship between IGS_base and IGS_total
relationship = df['IGS_base'].corr(df['IGS_total'])

# Export the result as a csv file
relationship.to_csv('/home/kman/VS_Code/projects/AirplaneModeAI/work/doData_Output.csv', index=False)
