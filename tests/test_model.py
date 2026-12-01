from pathlib import Path
from src.data_loader import load_data
from src.train import train_model

ROOT = Path(__file__).resolve().parents[1]

def test_classifier():
    X_train, X_test, y_train, y_test = load_data(ROOT / 'data/gaming_data.csv')
    assert len(X_train) == 800 and len(X_test) == 200
    model = train_model(X_train, y_train)
    assert set(model.predict(X_test)).issubset({0, 1})
