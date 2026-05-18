import pandas as pd

url = "https://raw.githubusercontent.com/irgroup/Qbias/main/allsides_balanced_news_headlines-texts.csv"

df = pd.read_csv(url)

# keep only what we need
df = df[['text', 'bias_rating']]

# drop empty rows
df = df.dropna()

# rename for consistency
df = df.rename(columns={'bias_rating': 'rating'})

print(df['rating'].value_counts())
print(df.shape)

df.to_csv('../data/clean_data.csv', index=False)
print("Saved!")