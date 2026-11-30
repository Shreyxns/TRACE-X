"""Quick baseline: keyword rules vs TF-IDF + Logistic Regression. Saves models/baseline.joblib.
For the full model comparison use ml/train_models.py."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib, pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tracex.labels import LABELS, keyword_label
from tracex.models import make_candidates

df = pd.read_csv("data/dataset.csv")
train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
pipe = make_candidates()["tfidf_char+word + LogReg"]
pipe.fit(pd.concat([train, val]).text, pd.concat([train, val]).label)

print("=== KEYWORD RULES (test: sentence patterns never seen in training) ===")
print(classification_report(test.label, [keyword_label(t)[0] for t in test.text], labels=LABELS, zero_division=0))
print("=== TF-IDF + LOGISTIC REGRESSION (same test) ===")
pred = pipe.predict(test.text)
print(classification_report(test.label, pred, labels=LABELS, zero_division=0))
print(confusion_matrix(test.label, pred, labels=LABELS))

for path in sorted(p for p in os.listdir("data") if p.startswith("test_independent")):
    hw = pd.read_csv(os.path.join("data", path))
    print(f"=== HAND-WRITTEN {path} ({len(hw)} rows) ===")
    print("keyword rules macro-F1:", round(f1_score(hw.label, [keyword_label(t)[0] for t in hw.text], labels=LABELS, average="macro", zero_division=0), 3))
    print("tfidf + LR    macro-F1:", round(f1_score(hw.label, pipe.predict(hw.text), labels=LABELS, average="macro", zero_division=0), 3))

os.makedirs("models", exist_ok=True)
joblib.dump(pipe, "models/baseline.joblib")
print("saved models/baseline.joblib")
