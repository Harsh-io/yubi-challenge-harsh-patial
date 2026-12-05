import json, sys

def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["call_id"]: r for r in map(json.loads, filter(str.strip, f))}

labels, results = load(sys.argv[1]), load(sys.argv[2])
failed = review = 0
for cid, lab in labels.items():
    res = results.get(cid)
    got = res["verdict"].upper() if res else "MISSING"
    flagged = {r["rule_id"] for r in (res or {}).get("rule_results", []) if r["verdict"].upper() == "VIOLATION"}
    want, required = lab["expected_verdict"], set(lab["required_rules"])
    ok = got in ("VIOLATION", "NEEDS_REVIEW") if want == "NOT_PASS" else got == want
    missed = required - flagged
    extra = flagged - required - set(lab["also_acceptable"])
    if want == "NOT_PASS":
        extra -= {"R07"}
        missed = set()
    review += got == "NEEDS_REVIEW"
    if not ok or missed or extra:
        failed += 1
        print(f"FAIL {cid} want={want} got={got} missed={sorted(missed)} extra={sorted(extra)}")
false_pass = sum(l["expected_verdict"] != "PASS" and results.get(c, {}).get("verdict", "").upper() == "PASS" for c, l in labels.items())
print(f"passed {len(labels) - failed}/{len(labels)} | false passes {false_pass} | needs review {review}")
sys.exit(1 if failed else 0)
