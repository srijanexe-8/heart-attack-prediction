from preprocess import load_and_preprocess
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib

X_train, X_test, y_train, y_test, scaler = load_and_preprocess("data/heart.csv")

models = {
    "logistic": LogisticRegression(),
    "rf": RandomForestClassifier(),
    "xgb": XGBClassifier()
}

best_model = None
best_score = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = f1_score(y_test, preds)

    print(f"{name}: {score}")

    if score > best_score:
        best_score = score
        best_model = model

# save model + scaler
joblib.dump(best_model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")