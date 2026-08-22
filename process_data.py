import pandas as pd

print("Data read ho raha hai...")
cols = ['Timestamp', 'Flow Duration', 'Subflow Fwd Pkts', 'Subflow Bwd Pkts', 
        'SYN Flag Cnt', 'ACK Flag Cnt', 'Subflow Fwd Byts', 'Subflow Bwd Byts', 'Label']

# CSV load karein
df = pd.read_csv("03-02-2018.csv", usecols=cols)
df.columns = df.columns.str.strip()

print("Timestamp process ho raha hai...")
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d/%m/%Y %H:%M:%S', errors='coerce')
df = df.dropna(subset=['Timestamp'])

# Feature Engineering
df['Is_Attack'] = df['Label'].apply(lambda x: 0 if str(x).strip().lower() == 'benign' else 1)
df['Total_Packets'] = df['Subflow Fwd Pkts'] + df['Subflow Bwd Pkts']
df['Total_Bytes'] = df['Subflow Fwd Byts'] + df['Subflow Bwd Byts']

# 5-second slice aggregation
df.set_index('Timestamp', inplace=True)
df.sort_index(inplace=True)

print("5-second time slices create ho rahe hain...")
time_sliced_df = df.resample('5s').agg({
    'Total_Packets': 'sum',
    'Total_Bytes': 'sum',
    'SYN Flag Cnt': 'sum',
    'ACK Flag Cnt': 'sum',
    'Flow Duration': 'mean',
    'Is_Attack': lambda x: 1 if (x.sum() > 0) else 0
}).fillna(0)

# Output save karein
output_file = "timeseries_5sec.csv"
time_sliced_df.to_csv(output_file)

print("\n--- Success! ---")
print(f"Data save ho gaya: {output_file}")
print(time_sliced_df.head())