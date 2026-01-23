import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    # wczytanie datasetu
    df = pd.read_csv(path)

    cols = [
        "Sleep Hours",
        "Work Hours per Week",
        "Exercise Level",
        "Happiness Score",
        "Social Interaction Score",
        "Stress Level"
    ]

    # wybor tylko potrzebnych kolumn
    df = df[cols]

    # zamiana kategorii Exercise Level na liczby
    mapping = {"None": 0, "Light": 1, "Moderate": 2, "High": 3}
    df["Exercise Level"] = df["Exercise Level"].map(mapping)

    # obliczenie praca/dzień
    df["Work Hours per Day"] = df["Work Hours per Week"] / 7
    df = df.drop(columns=["Work Hours per Week"])

    # usuniecie wszystkich rekordow z pustymi polami
    df = df.dropna()

    return df
