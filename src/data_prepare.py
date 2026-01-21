import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    """Load and clean dataset with multiple stress-related features."""
    df = pd.read_csv(path)

    cols = [
        "Sleep Hours",
        "Work Hours per Week",
        "Screen Time per Day (Hours)",
        "Exercise Level",
        "Happiness Score",
        "Social Interaction Score",
        "Stress Level"
    ]

    # wybieramy tylko potrzebne kolumny
    df = df[cols]

    # zamiana kategorii Exercise Level -> liczby
    mapping = {"None": 0, "Light": 1, "Moderate": 2, "High": 3}
    df["Exercise Level"] = df["Exercise Level"].map(mapping)

    # obliczamy prace/dzień
    df["Work Hours per Day"] = df["Work Hours per Week"] / 7
    df = df.drop(columns=["Work Hours per Week"])

    # usuwamy wszystkie rekordy z pustymi polami
    df = df.dropna()

    return df
