# TraceX

TraceX helps an investigator find what matters in a forensic phone extraction. It labels chat messages
(narcotics, financial, threat, evasion, normal), finds burner numbers, cross-case numbers and impossible
movement, and checks a suspect's statement against the records, citing the exact record IDs.
All data in this repository is synthetic. TraceX gives leads; the investigator decides.

## Quick start
```
python -m venv venv
venv\Scripts\activate          (Windows)      source venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
python run_all.py              (add --quick for a fast test run)
python app.py                  then open http://127.0.0.1:5000
```

## Folder map
| Path | What it is |
|---|---|
| `run_all.py` | one command: checks, dataset, model training, bulk data, scores, demo database |
| `app.py` | Flask server and API (includes `/api/classify`) |
| `tracex/db.py` | database tables |
| `tracex/synth.py` | two hand-built demo cases |
| `tracex/lexicon.py` | vocabulary and 296 hand-written sentence patterns (explicit / coded / hard-negative) |
| `tracex/datagen.py` | dataset generator: slot filling, Hinglish noise, dedup, split by pattern, quality checks |
| `tracex/models.py` | the scikit-learn model candidates and tuning grids |
| `tracex/labels.py` | labels and the hand-made keyword rules (the "dumb" baseline) |
| `tracex/bulk.py` | large synthetic case generator with planted patterns |
| `tracex/classify.py` | runs keyword / baseline model / HingBERT over messages |
| `tracex/patterns.py` | bursts, burner numbers, graph, cross-case |
| `tracex/geo.py` | distances and impossible movement |
| `tracex/verify.py` | statement claims and verdicts |
| `ml/build_dataset.py` | builds `data/dataset.csv` |
| `ml/train_models.py` | trains, compares, cross-validates, saves best model and reports |
| `ml/train_baseline.py` | quick two-model baseline |
| `ml/predict.py` | classify messages from the terminal |
| `ml/make_bulk.py`, `ml/evaluate_patterns.py` | bulk database and detector scoring |
| `ml/hingbert_colab.ipynb` | Colab notebook: fine-tune a Hinglish transformer (GPU, not run here) |
| `tests/` | `run_checks.py` (end to end) and `test_core.py` (pytest) |
| `data/test_independent*.csv` | 160 hand-written test messages the model never trains on |

## Honest limits
Synthetic data only. The dataset is large in rows but limited in sentence patterns, and the split is by
pattern, so scores are deliberately lower than a random split would give. Results move by 10+ points
depending on which patterns land in the test split, so quote the cross-validation figure.
Real UFDR parsing and real-world accuracy need lawful access to real, labelled data.

## Dashboard Update (December 2026)

TRACE-X includes a Flask-powered investigation dashboard with case selection, message analysis, location mapping, network visualization, statement verification, and message classification.

The dashboard uses the project's existing dark navy, teal, and orange visual theme. All findings are intended as investigative leads and should be reviewed by a human investigator.

