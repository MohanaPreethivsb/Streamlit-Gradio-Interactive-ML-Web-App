"""Trains the Project 4 decision tree and saves it for the app."""
import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]
df = sns.load_dataset("titanic")[["survived"] + FEATURES]
df["sex"] = (df["sex"] == "female").astype(int)  # female = 1, male = 0
X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df["survived"], test_size=0.2, random_state=42, stratify=df["survived"])
median_age = X_train["age"].median()
X_train = X_train.fillna({"age": median_age})
X_test = X_test.fillna({"age": median_age})

model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print("Test accuracy:", round(model.score(X_test, y_test), 3))
joblib.dump(model, "model.joblib")
