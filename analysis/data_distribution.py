import pandas as pd

df = pd.read_csv("data/Mental_Health_Lifestyle_Dataset.csv")

print(df["Stress Level"].value_counts())
print("\nProcentowo:")
print(df["Stress Level"].value_counts(normalize=True) * 100)
