"""
moduł trenowania modelu uczenia maszynowego dla aplikacji stresssense
wczytuje przygotowane dane dotyczące stylu życia, trenuje kilka klasyfikatorów, wybiera model
o najlepszej skuteczności i zapisuje go do późniejszego wykorzystania
"""

import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from data_prepare import load_data

BASE_DIR = os.path.dirname(__file__)

DATA_PATH = os.path.join(
    BASE_DIR, "..", "data", "Mental_Health_Lifestyle_Dataset.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "..", "model", "model.pkl"
)



def preprocess(dataframe):
    """
    podział zbioru danych na cechy i etykiety oraz wydzielenie zbioru treningowego i walidacyjnego.

    parametry: wejściowy zbiór danych

    zwraca:
        cechy zbioru treningowego
        zbioru walidacyjnego
        etykiety zbioru treningowego
        etykiety zbioru walidacyjnego

    """
    features = dataframe.drop("Stress Level", axis=1)
    labels = dataframe["Stress Level"]

    features_train, features_val, labels_train, labels_val = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    return features_train, features_val, labels_train, labels_val


def train_model(features_train, features_val, labels_train, labels_val):
    """
    trenowanie oraz porównanie modeli Logistic Regression i Random Forest

    modele są oceniane przy użyciu metryki F1-macro, która traktuje
    wszystkie klasy równorzędnie.
    W obu modelach zastosowano ważenie klas (class_weight="balanced")
    w celu ograniczenia wpływu nierównomiernego
    rozkładu etykiet stresu.

    zwraca: model o wyższej wartości f1-macro na zbiorze walidacyjnym
    """
    logistic_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
    logistic_model.fit(features_train, labels_train)
    logistic_f1 = f1_score(
        labels_val,
        logistic_model.predict(features_val),
        average="macro"
    )

    forest_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=1221
    )
    forest_model.fit(features_train, labels_train)
    forest_f1 = f1_score(
        labels_val,
        forest_model.predict(features_val),
        average="macro"
    )

    print(
        f"F1 Logistic (val): {logistic_f1:.3f}, "
        f"F1 RandomForest (val): {forest_f1:.3f}"
    )

    best_model = forest_model if forest_f1 >= logistic_f1 else logistic_model
    print("Wybrany model:", type(best_model).__name__)

    return best_model



def save(model):
    """
    zapis wytrenowanego modelu

    parametry:
    - wytrenowany model
    """
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as file:
        pickle.dump({"model": model}, file)


def main():
    """
    główna funkcja uruchamiająca proces trenowania modelu

    odpowiada za:
    - wczytanie danych
    - podział na zbiory treningowy i walidacyjny
    - trenowanie i wybór najlepszego modelu
    - zapis wytrenowanego modelu do pliku
    """
    dataframe = load_data(DATA_PATH)
    features_train, features_val, labels_train, labels_val = preprocess(dataframe)
    trained_model = train_model(
        features_train,
        features_val,
        labels_train,
        labels_val
    )

    save(trained_model)
    print("model zapisany:", MODEL_PATH)


if __name__ == "__main__":
    main()
