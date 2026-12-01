from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({'practice_hours': rng.integers(0, 30, n), 'average_accuracy': rng.uniform(20, 90, n).round(1), 'ping_ms': rng.integers(15, 180, n), 'teamwork_score': rng.integers(1, 11, n), 'experience_months': rng.integers(1, 60, n)})
score = (df.practice_hours*.09 + df.average_accuracy*.06 - df.ping_ms*.018 + df.teamwork_score*.3 + df.experience_months*.035 + rng.normal(0, 1.3, n))
df['win'] = (score > 6.5).astype(int)
(root/'data').mkdir(exist_ok=True)
df.to_csv(root/'data/gaming_data.csv', index=False)
