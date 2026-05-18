import pandas as pd

url = "https://raw.githubusercontent.com/irgroup/Qbias/main/allsides_balanced_news_headlines-texts.csv"

df = pd.read_csv(url)
print(df.shape)
print(df.columns.tolist())
print(df['bias_rating'].value_counts())
