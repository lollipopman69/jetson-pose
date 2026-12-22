import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# features are 12 points (x, y): shoulders, elbows, wrists, hips, knees, ankles
TRIM = 0.15  # part removed from the start and end of each recording
SWAP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]  # left <-> right


def augment(X, y):
    """Adds mirrored copies (left side becomes right) and slightly shaky copies."""
    mirrored = X.reshape(-1, 12, 2)[:, SWAP, :] * np.array([-1, 1])
    X2 = np.vstack([X, mirrored.reshape(-1, 24)])
    y2 = np.concatenate([y, y])
    rng = np.random.default_rng(42)
    shaky = X2 + rng.normal(0, 0.05, X2.shape)
    return np.vstack([X2, shaky]), np.concatenate([y2, y2])


def new_model():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                  random_state=42, n_jobs=-1)


df = pd.read_csv("data.csv")
print("Samples per action:")
print(df["label"].value_counts())

X = df.drop(columns=["label"]).values
y = df["label"].values

# the first and last frames of each recording are usually you moving into or
# out of position, so they carry the wrong label. Drop them.
keep = np.zeros(len(y), dtype=bool)
for name in np.unique(y):
    rows = np.where(y == name)[0]
    cut = int(len(rows) * TRIM)
    keep[rows[cut:len(rows) - cut]] = True
X, y = X[keep], y[keep]

# honest test: hide one block of each recording at a time (5 rounds).
# A random split puts near-identical neighbouring frames in both halves.
block = np.zeros(len(y), dtype=int)
for name in np.unique(y):
    rows = np.where(y == name)[0]
    block[rows] = np.arange(len(rows)) * 5 // len(rows)

pred = y.copy()
for b in range(5):
    test = block == b
    clf = new_model().fit(*augment(X[~test], y[~test]))
    pred[test] = clf.predict(X[test])
    print(f"round {b + 1} of 5 done")

print("\n", classification_report(y, pred, zero_division=0))
names = np.unique(y)
table = confusion_matrix(y, pred, labels=names)
print("Biggest mix-ups:")
pairs = [(table[i, j], names[i], names[j])
         for i in range(len(names)) for j in range(len(names)) if i != j]
for n, real, guess in sorted(pairs, reverse=True)[:5]:
    print(f"  {real} read as {guess}: {n} frames")

# final model uses all the kept data
clf = new_model().fit(*augment(X, y))
clf.n_jobs = 1  # faster for one frame at a time
joblib.dump(clf, "action_model.joblib")
print("Saved action_model.joblib")