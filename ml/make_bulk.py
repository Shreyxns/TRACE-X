import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracex.bulk import bulk_generate

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
t0 = time.time()
conn, truth = bulk_generate(n, seed=7, path=os.path.join("data", "bulk.db"), truth_path=os.path.join("data", "bulk_truth.json"))
q = lambda sql: conn.execute(sql).fetchone()[0]
print(f"{n} cases | {q('select count(*) from messages'):,} messages | {q('select count(*) from calls'):,} calls | "
      f"{q('select count(*) from locations'):,} locations | {q('select count(*) from contacts'):,} contacts | {time.time()-t0:.1f}s")
print("saved data/bulk.db and data/bulk_truth.json")
