import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path):
    df = pd.read_csv(path).dropna()
    X = df.drop(columns=['win'])
    y = df['win']
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
