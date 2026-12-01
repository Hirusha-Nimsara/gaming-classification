from pathlib import Path
import pandas as pd
import joblib

model = joblib.load(Path(__file__).resolve().parent / 'models/random_forest.pkl')
player = pd.DataFrame([{'practice_hours': 20, 'average_accuracy': 75, 'ping_ms': 35, 'teamwork_score': 8, 'experience_months': 24}])
print('Prediction:', 'Win' if model.predict(player)[0] == 1 else 'Lose')
