

from fairlearn.metrics import MetricFrame, demographic_parity_difference
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

def check_fairness(model, X_test, y_test, sf_test):
    y_pred = model.predict(X_test)
    metric_frame = MetricFrame(metrics=accuracy_score,
                               y_true=y_test,
                               y_pred=y_pred,
                               sensitive_features=sf_test)
    print("Accuracy by group:\n", metric_frame.by_group)
    dp_diff = demographic_parity_difference(y_test, y_pred, sensitive_features=sf_test)
    print("Demographic Parity Difference:", dp_diff)

def train_fair_model(X_train, y_train, sf_train, X_test, y_test, sf_test):
    fair_model = ExponentiatedGradient(
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        constraints=DemographicParity()
    )
    fair_model.fit(X_train, y_train, sensitive_features=sf_train)
    y_fair_pred = fair_model.predict(X_test)
    print("Fair Model Accuracy:", accuracy_score(y_test, y_fair_pred))
    dp_diff_fair = demographic_parity_difference(y_test, y_fair_pred, sensitive_features=sf_test)
    print("Fair Model Demographic Parity Difference:", dp_diff_fair)
    return fair_model
