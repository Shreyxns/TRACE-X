import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from tracex import synth, patterns, verify

@pytest.fixture(scope="module")
def conn(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db") / "test.db")
    return synth.seed_database(path)

def test_burner_is_found(conn):
    burners = patterns.detect_burners(patterns.contact_features(conn, "C0417"))
    assert [b["contact_id"] for b in burners] == ["C0417-C4"]

def test_cross_case_number(conn):
    assert patterns.cross_case_matches(conn)[0]["number"] == "+91-70039-00009"

def test_never_spoke_to_kabir_is_contradicted(conn):
    res = verify.verify_statement(conn, "C0417", "I have never spoken to Kabir Sheikh.")
    assert res[0]["verdict"] == "CONTRADICTED"
    assert "C0417-M003" in [e["id"] for e in res[0]["evidence"]]

def test_negative_claim_with_no_records_is_not_supported(conn):
    res = verify.verify_statement(conn, "C0417", "I never spoke to Divya on 10 August.")
    assert res[0]["verdict"] == "NOT_CONTRADICTED"

def test_home_claim_is_contradicted(conn):
    res = verify.verify_statement(conn, "C0417", "I was at home all evening on 14 August.")
    assert res[0]["verdict"] == "CONTRADICTED"

# ---- dataset ------------------------------------------------------------------------------
def test_dataset_split_has_no_shared_sentence_patterns():
    from tracex.datagen import build_dataset, check_dataset
    rows = build_dataset(300, seed=1)
    rep = check_dataset(rows)                       # raises if a pattern is in two splits
    assert rep["text_shared_across_splits"] == 0
    assert {r["split"] for r in rows} == {"train", "val", "test"}

def test_dataset_has_all_classes_and_kinds():
    from tracex.datagen import build_dataset
    rows = build_dataset(200, seed=2)
    assert {r["label"] for r in rows} == {"narcotics", "financial", "threat", "evasion", "normal"}
    assert {r["kind"] for r in rows} == {"explicit", "coded", "hardneg", "plain"}

def test_dataset_is_reproducible():
    from tracex.datagen import build_dataset
    assert build_dataset(100, seed=5) == build_dataset(100, seed=5)

def test_hard_negatives_fool_keyword_rules():
    from tracex.datagen import build_dataset
    from tracex.labels import keyword_label
    rows = [r for r in build_dataset(300, seed=3) if r["kind"] == "hardneg"]
    wrong = sum(keyword_label(r["text"])[0] != "normal" for r in rows)
    assert wrong / len(rows) > 0.2          # hard negatives must actually be hard

def test_extra_csv_is_merged(tmp_path):
    from tracex.datagen import build_dataset
    f = tmp_path / "x.csv"
    f.write_text("text,label\nmera apna test message,normal\n", encoding="utf-8")
    rows = build_dataset(50, seed=1, extra_csv=str(f))
    assert any(r["kind"] == "extra" for r in rows)

# ---- model ------------------------------------------------------------------------------
def test_baseline_model_trains_and_predicts():
    from tracex.datagen import build_dataset
    from tracex.models import make_candidates
    rows = build_dataset(300, seed=4)
    tr = [r for r in rows if r["split"] == "train"]
    pipe = make_candidates()["tfidf_char+word + LogReg"].fit([r["text"] for r in tr], [r["label"] for r in tr])
    proba = pipe.predict_proba(["number band kar dena ab", "kal match dekhne chalein?"])
    assert proba.shape == (2, 5) and abs(proba.sum(1) - 1).max() < 1e-6

# ---- bulk data ----------------------------------------------------------------------------
def test_bulk_data_and_burner_content_check(tmp_path):
    from tracex.bulk import bulk_generate
    conn, truth = bulk_generate(3, seed=3, path=str(tmp_path / "b.db"), truth_path=str(tmp_path / "t.json"))
    assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] > 5000
    assert conn.execute("SELECT COUNT(*) FROM message_truth").fetchone()[0] == conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

def test_api_classify_and_cases():
    import app
    c = app.app.test_client()
    assert c.get("/api/cases").status_code == 200
    assert c.post("/api/classify", json={}).status_code == 400
