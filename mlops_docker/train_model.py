import os, json, pickle
from datetime import datetime

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def train_model():
    print("Загрузка набора данных Iris...")

    TEST_SIZE = float(os.environ.get("TEST_SIZE", "0.3"))
    RANDOM_STATE = int(os.environ.get("RANDOM_STATE", "42"))
    N_ESTIMATORS = int(os.environ.get("N_ESTIMATORS", "100"))
    output_dir = os.environ.get("OUTPUT_DIR", "/app/models")
    os.makedirs(output_dir, exist_ok=True)

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print("Обучение модели RandomForest...")
    model = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    print("Оценка модели...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Точность модели: {accuracy:.4f}")

    model_path = os.path.join(output_dir, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Модель сохранена: {model_path}")

    metrics = {
        "accuracy": float(accuracy),
        "n_samples_train": len(X_train),
        "n_samples_test": len(X_test),
        "timestamp": datetime.now().isoformat()
    }
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Метрики сохранены: {metrics_path}")

if __name__ == "__main__":
    train_model()
