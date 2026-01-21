import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from data_prepare import load_data

DATA_PATH = os.path.join("..", "data", "Mental_Health_Lifestyle_Dataset.csv")
MODEL_PATH = os.path.join("..", "model", "model.pkl")

def preprocess(df):
    X = df.drop("Stress Level", axis=1)
    y = df["Stress Level"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Bez skalera - RF lepiej wykorzystuje oryginalne wartości
    return X_train, y_train, None

def train_model(X_train, y_train):
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    f1_lr = f1_score(y_train, lr.predict(X_train), average="macro")

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=4,
        random_state=1221
    )
    rf.fit(X_train, y_train)
    f1_rf = f1_score(y_train, rf.predict(X_train), average="macro")

    print(f"F1 Logistic: {f1_lr:.3f}, F1 RandomForest: {f1_rf:.3f}")
    best = rf if f1_rf >= f1_lr else lr
    print("Wybrany model:", type(best).__name__)
    return best

def save(model, scaler):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler}, f)

def main():
    df = load_data(DATA_PATH)
    X_train, y_train, scaler = preprocess(df)
    model = train_model(X_train, y_train)
    save(model, scaler)
    print("Model zapisany →", MODEL_PATH)

if __name__ == "__main__":
    main()
