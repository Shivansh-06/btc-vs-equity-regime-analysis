import numpy as np
from sklearn.linear_model import LogisticRegression


class LogisticModel:
    """
    Logistic regression anchor model.

    Purpose:
    - Interpretability
    - Coefficient stability analysis
    - Regime sensitivity studies
    """

    def __init__(self, random_state=42):
        self.model = LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state
        )

    def fit(self, X, y):
        """
        Fit the model on training data.
        """
        self.model.fit(X, y)

    def predict(self, X):
        """
        Predict class labels.
        """
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Predict probabilities (optional, but useful later).
        """
        return self.model.predict_proba(X)

    def coefficients(self):
        """
        Return model coefficients as 1D numpy array.
        Shape: (n_features,)
        """
        return self.model.coef_.flatten()
