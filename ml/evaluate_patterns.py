"""Scores the pattern detectors against the planted truth in the bulk data. Prints real numbers, good or bad.

Burner detection is run twice: once where message content is judged by the keyword rules, once where it is
judged by the trained model (models/baseline.joblib). The bulk messages use only sentence patterns from the
TEST split, so the model has never seen them.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
from tracex import db, patterns, geo, classify
from tracex.labels import LABELS

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "bulk.db")
truth = json.load(open(os.path.join("data", "bulk_truth.json")))
conn = db.connect(path)
conn.execute("UPDATE messages SET label=NULL, label_conf=NULL")
conn.commit()
t0 = time.time()

def score_burners(source):
    feats = {t["case_id"]: patterns.contact_features(conn, t["case_id"]) for t in truth}
    for name, min_illicit in (("behaviour only (no content check)", 0.0), (f"behaviour + content check ({source})", 0.3)):
        tp = fp = fn = fp_decoy = 0
        for t in truth:
            found = {b["contact_id"] for b in patterns.detect_burners(feats[t["case_id"]], min_illicit=min_illicit)}
            real = set(t["burners"])
            tp += len(found & real); fp += len(found - real); fn += len(real - found)
            fp_decoy += len(found & set(t["decoys"]))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        print(f"BURNER DETECTION, {name}, {len(truth)} cases: precision {prec:.2f}, recall {rec:.2f}  "
              f"(tp={tp}, fp={fp}, fn={fn}; decoy false alarms={fp_decoy})")

score_burners("keyword rules")

if os.path.exists("models/baseline.joblib"):
    for t in truth:
        classify.label_case_messages(conn, t["case_id"], "baseline")
    rows = conn.execute("SELECT m.label p, t.label y FROM messages m JOIN message_truth t USING(msg_id)").fetchall()
    y, p = [r["y"] for r in rows], [r["p"] for r in rows]
    print(f"MESSAGE CLASSIFIER on {len(rows):,} bulk messages (unseen patterns): accuracy {accuracy_score(y, p):.3f}, "
          f"macro-F1 {f1_score(y, p, labels=LABELS, average='macro', zero_division=0):.3f}")
    score_burners("trained model")
else:
    print("(models/baseline.joblib not found: run ml/train_models.py to also score the trained-model content check)")

counts = Counter(n for t in truth for n in set(t["burner_numbers"]))
expected = {n for n, c in counts.items() if c >= 2}
got = {m["number"] for m in patterns.cross_case_matches(conn)}
print(f"CROSS-CASE MATCHES: expected {len(expected)} shared numbers, found {len(got & expected)}, extra {len(got - expected)}")
planted = sum(t["spoof_jumps"] for t in truth)
flagged = sum(1 for t in truth if geo.impossible_jumps(conn, t["case_id"]))
print(f"IMPOSSIBLE-MOVEMENT: {planted} cases had a planted jump, {flagged} cases flagged")
print(f"analysis time: {time.time()-t0:.1f}s")
