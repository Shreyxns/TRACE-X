import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracex import db, synth, patterns, geo, verify, classify
from tracex.labels import keyword_label, build_dataset

conn = synth.seed_database()
classify.label_case_messages(conn, "C0417", "keyword")

assert conn.execute("SELECT COUNT(*) FROM messages WHERE case_id='C0417'").fetchone()[0] == 20
feats = patterns.contact_features(conn, "C0417")
burners = patterns.detect_burners(feats)
print("burners:", [b["contact_id"] for b in burners], burners[0]["reason"])
assert [b["contact_id"] for b in burners] == ["C0417-C4"]
print("cross-case:", patterns.cross_case_matches(conn))
assert patterns.cross_case_matches(conn)[0]["number"] == "+91-70039-00009"
assert abs(geo.haversine_km(26.8467, 80.9462, 26.8830, 81.0200) - 8.4) < 1.0
print("jumps:", geo.impossible_jumps(conn, "C0417"))
G = patterns.build_graph(conn, "C0417"); print("graph:", G.number_of_nodes(), "nodes", G.number_of_edges(), "edges")
print("communities:", patterns.graph_summary(G)["communities"])

stmt = ("I have never spoken to Kabir Sheikh. I was at home all evening on 14 August. "
        "I have no knowledge of any hawala or money transfer dealings, and I did not communicate "
        "with anyone about money between August 13 and 16.")
res = verify.verify_statement(conn, "C0417", stmt)
for r in res:
    print(r["type"], "|", r["verdict"], "|", [e["id"] for e in r["evidence"]])
assert [r["verdict"] for r in res] == ["CONTRADICTED"] * 4
pos = verify.verify_statement(conn, "C0417", "I spoke to Maa on 10 August.")
print("positive:", pos[0]["verdict"], [e["id"] for e in pos[0]["evidence"]])
neg_none = verify.verify_statement(conn, "C0417", "I never spoke to Divya on 10 August.")
print("no-contradiction:", neg_none[0]["verdict"])
rows = build_dataset(200); print("dataset rows:", len(rows), {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")})
from tracex.datagen import check_dataset; check_dataset(rows)
print("ALL CHECKS PASSED")
