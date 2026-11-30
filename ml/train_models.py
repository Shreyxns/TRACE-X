"""Full, structured model training and evaluation.

Steps (each prints what it is doing):
  1. load data/dataset.csv (train / val / test split by sentence pattern) + hand-written test files
  2. train every candidate model on TRAIN, score on VAL and TEST, plus the keyword rules
  3. small hyper-parameter search on VAL for LogReg and LinearSVC
  4. pick the best model by VAL macro-F1 (test is never used to choose)
  5. grouped 5-fold cross-validation of the winner (folds never share a sentence pattern)
  6. refit the winner on TRAIN+VAL, final scores on TEST, per-kind scores, hand-written scores
  7. confidence-threshold table, learning curve vs number of sentence patterns, error analysis
  8. save models/baseline.joblib, models/metrics.json and charts/tables in reports/

Usage: python ml/train_models.py            (about 1-3 minutes)
       python ml/train_models.py --quick    (skip grid search, CV and learning curve)
"""
import argparse, copy, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, GroupKFold, PredefinedSplit
from tracex.labels import LABELS, keyword_label
from tracex.models import GRIDS, make_candidates

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)
T0 = time.time()
def step(msg): print(f"\n[{time.time() - T0:5.0f}s] {msg}", flush=True)
def mf1(y, p): return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)

# 1 --------------------------------------------------------------------------------------------
step("1. loading data")
df = pd.read_csv("data/dataset.csv")
train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
trval = pd.concat([train, val]).reset_index(drop=True)
hand = {os.path.basename(p): pd.read_csv(p) for p in sorted(glob.glob("data/test_independent*.csv"))}
print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | hand-written files: "
      f"{ {k: len(v) for k, v in hand.items()} }")

# 2 --------------------------------------------------------------------------------------------
step("2. training every candidate on TRAIN")
rows, fitted = [], {}
kw_val, kw_test = [keyword_label(t)[0] for t in val.text], [keyword_label(t)[0] for t in test.text]
rows.append({"model": "keyword rules (hand-made)", "val_macro_f1": mf1(val.label, kw_val),
             "test_macro_f1": mf1(test.label, kw_test), "test_accuracy": accuracy_score(test.label, kw_test), "fit_s": 0})
for name, pipe in make_candidates(args.seed).items():
    t = time.time()
    pipe.fit(train.text, train.label)
    pv, pt = pipe.predict(val.text), pipe.predict(test.text)
    rows.append({"model": name, "val_macro_f1": mf1(val.label, pv), "test_macro_f1": mf1(test.label, pt),
                 "test_accuracy": accuracy_score(test.label, pt), "fit_s": round(time.time() - t, 1)})
    fitted[name] = pipe
    print(f"  {name:32s} val F1 {rows[-1]['val_macro_f1']:.3f}  test F1 {rows[-1]['test_macro_f1']:.3f}  ({rows[-1]['fit_s']}s)")

# 3 --------------------------------------------------------------------------------------------
best_params = {}
if not args.quick:
    step("3. hyper-parameter search (train -> val, test untouched)")
    X = pd.concat([train, val]).reset_index(drop=True)
    ps = PredefinedSplit([-1] * len(train) + [0] * len(val))
    for name, grid in GRIDS.items():
        gs = GridSearchCV(make_candidates(args.seed)[name], grid, cv=ps, scoring="f1_macro", refit=False, n_jobs=1)
        gs.fit(X.text, X.label)
        best_params[name] = gs.best_params_
        tuned = make_candidates(args.seed)[name].set_params(**gs.best_params_).fit(train.text, train.label)
        tn = name + " [tuned]"
        rows.append({"model": tn, "val_macro_f1": mf1(val.label, tuned.predict(val.text)),
                     "test_macro_f1": mf1(test.label, tuned.predict(test.text)),
                     "test_accuracy": accuracy_score(test.label, tuned.predict(test.text)), "fit_s": 0})
        fitted[tn] = tuned
        print(f"  {name}: best {gs.best_params_}  val F1 {rows[-1]['val_macro_f1']:.3f}")
else:
    step("3. (skipped: --quick)")

# 4 --------------------------------------------------------------------------------------------
# The validation split holds only a few sentence patterns, so one number from it is noisy.
# The winner is therefore chosen by GROUPED cross-validation on TRAIN+VAL (folds never share a pattern).
from joblib import Parallel, delayed
cv_table = {}
def _fold(name, a, b):
    m = clone(fitted[name]).fit(trval.text[a], trval.label[a])
    return mf1(trval.label[b], m.predict(trval.text[b]))
if not args.quick:
    step("4. grouped 4-fold cross-validation of every model (this picks the winner)")
    folds = list(GroupKFold(4).split(trval.text, trval.label, trval.group))
    for name in fitted:
        if name.startswith("majority"):
            continue
        sc = Parallel(n_jobs=-1)(delayed(_fold)(name, a, b) for a, b in folds)
        cv_table[name] = (float(np.mean(sc)), float(np.std(sc)))
        print(f"  {name:38s} CV macro-F1 {cv_table[name][0]:.3f} +/- {cv_table[name][1]:.3f}")
comp = pd.DataFrame(rows)
comp["cv_macro_f1"] = comp.model.map(lambda m: cv_table.get(m, (np.nan, np.nan))[0])
comp["cv_std"] = comp.model.map(lambda m: cv_table.get(m, (np.nan, np.nan))[1])
sort_col = "val_macro_f1" if args.quick else "cv_macro_f1"
comp = comp.sort_values(sort_col, ascending=False).reset_index(drop=True)
comp.round(4).to_csv("reports/model_comparison.csv", index=False)
step(f"   model comparison (sorted by {sort_col})")
print(comp.round(3).to_string(index=False))
ml_only = comp[~comp.model.str.startswith(("keyword", "majority"))]
best_name = ml_only.iloc[0].model
print(f"\nWINNER (chosen without looking at the test split): {best_name}")

# 5 --------------------------------------------------------------------------------------------
cv = {}
if not args.quick:
    step("5. winner: cross-validation result")
    cv = {"mean": cv_table[best_name][0], "std": cv_table[best_name][1]}
    print(f"  macro-F1 {cv['mean']:.3f} +/- {cv['std']:.3f}  (every fold tests on sentence patterns it never trained on)")

# 6 --------------------------------------------------------------------------------------------
step("6. refit winner on TRAIN+VAL and run the final test")
final = clone(fitted[best_name]).fit(trval.text, trval.label)
proba = final.predict_proba(test.text)
pred = final.classes_[proba.argmax(1)]
conf = proba.max(1)
print(classification_report(test.label, pred, labels=LABELS, zero_division=0, digits=3))
cm = confusion_matrix(test.label, pred, labels=LABELS)
print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
test["pred"], test["conf"] = pred, conf
by_kind = {k: {"n": int(len(g)), "accuracy": round(accuracy_score(g.label, g.pred), 3)} for k, g in test.groupby("kind")}
print("accuracy by message kind:", by_kind)
print("   (explicit = obvious trigger words, coded = same meaning without trigger words,"
      " hardneg = normal chat that contains trigger words)")
kwp = np.array(kw_test)
print("keyword rules on the same kinds:", {k: round(float((kwp[test.kind == k] == test.label[test.kind == k]).mean()), 3) for k in by_kind})

hand_res = {}
for fn, h in hand.items():
    hp = final.predict(h.text)
    hand_res[fn] = {"n": int(len(h)), "model_macro_f1": round(mf1(h.label, hp), 3),
                    "model_accuracy": round(accuracy_score(h.label, hp), 3),
                    "keyword_macro_f1": round(mf1(h.label, [keyword_label(t)[0] for t in h.text]), 3)}
    print(f"hand-written {fn}: model F1 {hand_res[fn]['model_macro_f1']}  keyword F1 {hand_res[fn]['keyword_macro_f1']}")

# 7 --------------------------------------------------------------------------------------------
step("7. confidence table, learning curve, errors, features, charts")
thr_rows = []
for thr in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
    m = conf >= thr
    thr_rows.append({"min_confidence": thr, "share_of_messages_kept": round(float(m.mean()), 3),
                     "accuracy_on_kept": round(float(accuracy_score(test.label[m], pred[m])), 3) if m.any() else None})
thr = pd.DataFrame(thr_rows)
thr.to_csv("reports/confidence_table.csv", index=False)
print(thr.to_string(index=False))

curve = []
if not args.quick:
    groups = np.array(sorted(trval.group.unique()))
    rng = np.random.RandomState(args.seed)
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        vals = []
        for rep in range(3 if frac < 1 else 1):
            keep = set(rng.choice(groups, max(5, int(len(groups) * frac)), replace=False))
            sub = trval[trval.group.isin(keep)]
            m = clone(fitted[best_name]).fit(sub.text, sub.label)
            vals.append(mf1(test.label, m.predict(test.text)))
        curve.append({"share_of_sentence_patterns": frac, "n_rows": int(len(sub)), "test_macro_f1": round(float(np.mean(vals)), 3)})
        print(f"  {int(frac * 100):3d}% of sentence patterns ({len(sub):6,} rows) -> test macro-F1 {curve[-1]['test_macro_f1']}")
    plt.figure(figsize=(6, 4))
    plt.plot([c["share_of_sentence_patterns"] * 100 for c in curve], [c["test_macro_f1"] for c in curve], "o-")
    plt.xlabel("% of training sentence patterns used"); plt.ylabel("test macro-F1")
    plt.title("More DIFFERENT patterns help; more copies of the same do not"); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("reports/learning_curve.png", dpi=130); plt.close()

errs = test[test.pred != test.label][["text", "label", "pred", "conf", "kind", "group"]].sort_values("conf", ascending=False)
errs.head(500).to_csv("reports/errors.csv", index=False)
print(f"misclassified test messages: {len(errs)} (top 500 saved to reports/errors.csv). Most confident mistakes:")
for _, r in errs.head(8).iterrows():
    print(f"  true={r.label:9s} pred={r.pred:9s} conf={r.conf:.2f} | {r.text}")

# top features (only for linear models)
try:
    f, clf = final.named_steps["f"], final.named_steps["clf"]
    if hasattr(clf, "coef_"):
        names = np.array(f.get_feature_names_out())
        with open("reports/top_features.txt", "w", encoding="utf-8") as fh:
            for i, c in enumerate(clf.classes_):
                top = names[np.argsort(clf.coef_[i])[-15:][::-1]]
                fh.write(f"{c}: " + " | ".join(t.split("__", 1)[-1] for t in top) + "\n")
        print("saved reports/top_features.txt")
except Exception as e:
    print("top features skipped:", e)

fig, ax = plt.subplots(figsize=(5.5, 4.6))
cmn = cm / cm.sum(1, keepdims=True)
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(5)); ax.set_xticklabels(LABELS, rotation=40, ha="right"); ax.set_yticks(range(5)); ax.set_yticklabels(LABELS)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black", fontsize=9)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix (test)\n{best_name}", fontsize=9)
plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 3.8))
c2 = comp.iloc[::-1]
ax.barh(c2.model, c2.test_macro_f1, color=["#ff6b35" if m == best_name else "#8fa3b8" for m in c2.model])
ax.set_xlabel("test macro-F1 (unseen sentence patterns)"); ax.set_xlim(0, 1); ax.grid(axis="x", alpha=.3)
plt.tight_layout(); plt.savefig("reports/model_comparison.png", dpi=130); plt.close()

# 8 --------------------------------------------------------------------------------------------
step("8. saving")
p, r, f, _ = precision_recall_fscore_support(test.label, pred, labels=LABELS, zero_division=0)
metrics = {
    "winner": best_name, "best_params": best_params, "n_train": int(len(trval)), "n_test": int(len(test)),
    "test_accuracy": round(float(accuracy_score(test.label, pred)), 4), "test_macro_f1": round(mf1(test.label, pred), 4),
    "per_class": {l: {"precision": round(float(a), 3), "recall": round(float(b), 3), "f1": round(float(c), 3)}
                  for l, a, b, c in zip(LABELS, p, r, f)},
    "by_kind": by_kind, "cross_validation": cv, "hand_written": hand_res, "learning_curve": curve,
    "keyword_rules_test_macro_f1": round(mf1(test.label, kw_test), 4),
}
json.dump(metrics, open("models/metrics.json", "w"), indent=1)
joblib.dump(final, "models/baseline.joblib")
print("saved models/baseline.joblib, models/metrics.json, reports/*")
print(f"\nFINAL: {best_name} | test macro-F1 {metrics['test_macro_f1']} | keyword rules {metrics['keyword_rules_test_macro_f1']}")
