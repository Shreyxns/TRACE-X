"""One command that builds everything: checks, demo database, dataset, model training, bulk data, scores.

Usage:  python run_all.py                       (defaults: 8000 messages/class, 40 bulk cases)
        python run_all.py --quick               (small and fast: 2000/class, 10 cases, no grid search or CV)
        python run_all.py --per-class 20000 --cases 100      (bigger)
"""
import argparse, os, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--cases", type=int, default=40, help="number of bulk synthetic cases")
ap.add_argument("--per-class", type=int, default=8000, help="unique messages per class in the training dataset")
ap.add_argument("--labels", choices=["keyword", "baseline"], default="baseline", help="which model labels the demo cases")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--skip-tests", action="store_true")
args = ap.parse_args()
if args.quick:
    args.per_class, args.cases = 2000, 10
PY = sys.executable
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def run(*cmd):
    print("\n$", " ".join(cmd), flush=True)
    r = subprocess.run([PY, *cmd])
    if r.returncode:
        sys.exit(r.returncode)

t0 = time.time()
if not args.skip_tests:
    run("tests/run_checks.py")
run("ml/build_dataset.py", str(args.per_class))
run("ml/train_models.py", *(["--quick"] if args.quick else []))
run("ml/make_bulk.py", str(args.cases))
run("ml/evaluate_patterns.py")

sys.path.insert(0, os.getcwd())
from tracex import synth, classify
conn = synth.seed_database()
for case in ("C0417", "C0298"):
    n = classify.label_case_messages(conn, case, args.labels)
    print(f"labelled {n} messages in {case} with the {args.labels} model")
print(f"\nDONE in {time.time() - t0:.0f}s. Start the app with:  python app.py   then open http://127.0.0.1:5000")
print("To browse the big synthetic data instead:  set TRACEX_DB=data/bulk.db (Windows)  or  export TRACEX_DB=data/bulk.db (Mac/Linux)  then python app.py")
