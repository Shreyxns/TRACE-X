"""Classify messages from the command line with the trained model.
Usage: python ml/predict.py "sab chat delete kar de" "kal match dekhne chalein?"
       python ml/predict.py --file messages.txt      (one message per line)"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracex import classify

ap = argparse.ArgumentParser()
ap.add_argument("texts", nargs="*")
ap.add_argument("--file")
a = ap.parse_args()
texts = list(a.texts)
if a.file:
    texts += [l.strip() for l in open(a.file, encoding="utf-8") if l.strip()]
if not texts:
    sys.exit("give at least one message")
pipe = classify.load_baseline()
for t, p in zip(texts, pipe.predict_proba(texts)):
    top = sorted(zip(pipe.classes_, p), key=lambda x: -x[1])[:3]
    print(f"{top[0][0]:10s} {top[0][1]:.0%} | " + ", ".join(f"{c} {x:.0%}" for c, x in top[1:]) + f" | {t}")
