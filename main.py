from pathlib import Path
import joblib
from src.data_loader import load_data
from src.train import train_model
from src.evaluate import evaluate

ROOT = Path(__file__).resolve().parent

def main():
    X_train, X_test, y_train, y_test = load_data(ROOT / 'data/gaming_data.csv')
    model = train_model(X_train, y_train)
    report = evaluate(model, X_test, y_test)
    print(report)
    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'outputs').mkdir(exist_ok=True)
    joblib.dump(model, ROOT / 'models/random_forest.pkl')
    (ROOT / 'outputs/results.txt').write_text(report, encoding='utf-8')

if __name__ == '__main__':
    main()
