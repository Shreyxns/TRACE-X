from flask import Flask, jsonify, request, render_template
import os
from tracex import db, patterns, geo, verify, classify
from tracex.db import ROOT

app = Flask(__name__)

def rows(sql, args=()):
    conn = db.connect()
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/cases")
def cases():
    return jsonify(rows("SELECT * FROM cases"))

@app.route("/api/case/<case_id>/summary")
def summary(case_id):
    conn = db.connect()
    try:
        feats = patterns.contact_features(conn, case_id)
        burners = patterns.detect_burners(feats)
        flagged = conn.execute("SELECT COUNT(*) n FROM messages WHERE case_id=? AND label IS NOT NULL AND label!='normal'", (case_id,)).fetchone()["n"]
        return jsonify({
            "messages": conn.execute("SELECT COUNT(*) n FROM messages WHERE case_id=?", (case_id,)).fetchone()["n"],
            "calls": conn.execute("SELECT COUNT(*) n FROM calls WHERE case_id=?", (case_id,)).fetchone()["n"],
            "locations": conn.execute("SELECT COUNT(*) n FROM locations WHERE case_id=?", (case_id,)).fetchone()["n"],
            "flagged_messages": flagged, "burners": burners,
            "cross_case": patterns.cross_case_matches(conn),
            "impossible_jumps": geo.impossible_jumps(conn, case_id)})
    finally:
        conn.close()

@app.route("/api/case/<case_id>/messages")
def messages(case_id):
    limit = min(int(request.args.get("limit", 1000)), 5000)
    return jsonify(rows("SELECT m.*, s.name sender, r.name receiver FROM messages m JOIN contacts s ON s.contact_id=m.sender_id "
                        "JOIN contacts r ON r.contact_id=m.receiver_id WHERE m.case_id=? ORDER BY m.ts LIMIT ?", (case_id, limit)))

@app.route("/api/case/<case_id>/locations")
def locations(case_id):
    return jsonify(rows("SELECT * FROM locations WHERE case_id=? ORDER BY ts", (case_id,)))

@app.route("/api/case/<case_id>/graph")
def graph(case_id):
    conn = db.connect()
    try:
        G = patterns.build_graph(conn, case_id)
        s = patterns.graph_summary(G)
        return jsonify({"nodes": [{"id": n, "name": d["name"], "degree": round(s["degree"][n], 2),
                                   "betweenness": round(s["betweenness"][n], 2)} for n, d in G.nodes(data=True)],
                        "edges": [{"source": a, "target": b, "weight": d["weight"]} for a, b, d in G.edges(data=True)],
                        "communities": s["communities"]})
    finally:
        conn.close()

@app.route("/api/case/<case_id>/verify", methods=["POST"])
def verify_api(case_id):
    statement = (request.get_json(force=True) or {}).get("statement", "").strip()
    if not statement:
        return jsonify({"error": "statement is required"}), 400
    conn = db.connect()
    try:
        results = verify.verify_statement(conn, case_id, statement)
        db.audit(conn, "investigator", "verify_statement", f"{case_id}: {statement[:120]}")
        return jsonify(results)
    finally:
        conn.close()

@app.route("/api/classify", methods=["POST"])
def classify_api():
    """Classify one or more messages with the trained model: {"text": "..."} or {"texts": [...]}."""
    body = request.get_json(force=True) or {}
    texts = body.get("texts") or ([body["text"]] if body.get("text") else [])
    if not texts:
        return jsonify({"error": "text is required"}), 400
    backend = "baseline" if os.path.exists(os.path.join(ROOT, "models", "baseline.joblib")) else "keyword"
    if backend == "keyword":
        return jsonify({"backend": backend, "results": [{"text": t, "label": lab, "confidence": conf, "probabilities": {}}
                        for t, (lab, conf) in zip(texts, classify.predict(texts, "keyword"))]})
    pipe = classify.load_baseline()
    proba = pipe.predict_proba(texts)
    return jsonify({"backend": backend, "results": [
        {"text": t, "label": str(pipe.classes_[p.argmax()]), "confidence": round(float(p.max()), 3),
         "probabilities": {str(c): round(float(x), 3) for c, x in zip(pipe.classes_, p)}} for t, p in zip(texts, proba)]})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
