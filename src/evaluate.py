from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)
    return (f'Accuracy: {accuracy_score(y_test, predictions):.4f}\n'
            + classification_report(y_test, predictions, labels=[0, 1], target_names=['Lose', 'Win'], zero_division=0)
            + '\nConfusion matrix:\n' + str(confusion_matrix(y_test, predictions, labels=[0, 1])))
