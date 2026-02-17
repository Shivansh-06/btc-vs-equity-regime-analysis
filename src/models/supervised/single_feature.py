from sklearn.linear_model import LogisticRegression


class SingleFeatureLogistic:
    def __init__(self, feature_name):
        self.feature_name = feature_name
        self.model = LogisticRegression(
            solver="lbfgs",
            max_iter=1000
        )

    def fit(self, X, y):
        X_sub = X[[self.feature_name]]
        self.model.fit(X_sub, y)

    def predict(self, X):
        X_sub = X[[self.feature_name]]
        return self.model.predict(X_sub)

    def coef_(self):
        return float(self.model.coef_[0][0])
