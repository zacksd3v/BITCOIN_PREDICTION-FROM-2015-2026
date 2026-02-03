import pandas as pd
import requests

# 1. Fetch data from the primary source (limit=0 gets all history)
url = "https://api.alternative.me/fng/?limit=0&format=json"
response = requests.get(url)
data = response.json()['data']

# 2. Convert to DataFrame
df = pd.DataFrame(data)

# 3. Format Date: Convert Unix timestamp to readable date
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
df.rename(columns={'timestamp': 'date', 'value': 'fng_score', 'value_classification': 'sentiment'}, inplace=True)

# 4. Save to CSV
df.to_csv('bitcoin_fear_greed_2026.csv', index=False)
print("Real historical data generated: bitcoin_fear_greed_2026.csv")
