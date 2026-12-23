import json
import sys
import urllib.request

from clera_gate import evaluate_question, normalize
from harness import SNAPSHOT, load_profile

company, job_id = sys.argv[1], sys.argv[2]
url = f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs/{job_id}?questions=true"
with urllib.request.urlopen(url, timeout=10) as response:
    job = json.load(response)

snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
profile = load_profile(snapshot["payload"]["profiles"]["in_grad"])

print(ascii(job["title"]))
for q in normalize(job):
    d = evaluate_question(q, profile)
    print(f"{d.status:<16} {d.rule_id:<28} {ascii(q.label)}")