from sklearn.ensemble import RandomForestClassifier
# Train a Random Forest classifier to predict gaming match outcomes.
def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model
