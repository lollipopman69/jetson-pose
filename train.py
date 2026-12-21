import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("data.csv")
print("Samples per action:")
print(df["label"].value_counts())

X = df.drop(columns=["label"]).values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print("\nTest accuracy:", round(accuracy_score(y_test, pred), 3))
print("\nConfusion matrix (rows = true, cols = predicted):")
print(clf.classes_)
print(confusion_matrix(y_test, pred, labels=clf.classes_))
print("\n", classification_report(y_test, pred))

joblib.dump(clf, "action_model.joblib")
print("Saved action_model.joblib")