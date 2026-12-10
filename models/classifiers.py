# Concrete OOP model wrappers (Inheritance & Polymorphism)
"""
Concrete model wrappers demonstrating Inheritance and Polymorphism.
"""
from models.base_model import PredictionModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

class LogisticModel(PredictionModel):
    def __init__(self):
        self.model = LogisticRegression(random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y) -> dict:
        preds = self.predict(X)
        return {
            "Accuracy": accuracy_score(y, preds),
            "Precision": precision_score(y, preds, zero_division=0),
            "Recall": recall_score(y, preds, zero_division=0),
            "F1-Score": f1_score(y, preds, zero_division=0)
        }

class RandomForestModel(PredictionModel):
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y) -> dict:
        preds = self.predict(X)
        return {
            "Accuracy": accuracy_score(y, preds),
            "Precision": precision_score(y, preds, zero_division=0),
            "Recall": recall_score(y, preds, zero_division=0),
            "F1-Score": f1_score(y, preds, zero_division=0)
        }

class GradientBoostingModel(PredictionModel):
    def __init__(self):
        self.model = GradientBoostingClassifier(random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y) -> dict:
        preds = self.predict(X)
        return {
            "Accuracy": accuracy_score(y, preds),
            "Precision": precision_score(y, preds, zero_division=0),
            "Recall": recall_score(y, preds, zero_division=0),
            "F1-Score": f1_score(y, preds, zero_division=0)
        }