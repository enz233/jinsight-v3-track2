import json

d = json.load(open("/tmp/comp.json"))

print("========== PHASES(完整) ==========")
for ph in d.get("phases", []):
    print("---")
    for k in ["id", "index", "name", "start", "end", "status", "max_submissions",
              "max_submissions_per_day", "is_scoring_only", "is_active", "execution_time_limit"]:
        if k in ph:
            print(f"  {k}: {ph[k]}")
    if "data" in ph and ph["data"]:
        print("  data:", json.dumps(ph["data"], ensure_ascii=False)[:800])
    if "ingestion_program" in ph and ph["ingestion_program"]:
        print("  ingestion_program:", json.dumps(ph["ingestion_program"], ensure_ascii=False)[:300])
    if "scoring_program" in ph and ph["scoring_program"]:
        print("  scoring_program:", json.dumps(ph["scoring_program"], ensure_ascii=False)[:300])

print("\n========== PAGES(完整 content) ==========")
for p in d.get("pages", []):
    pid = p.get("id")
    title = p.get("title")
    print(f"\n----- PAGE id={pid} title={title} -----")
    print(p.get("content", ""))

print("\n========== LEADERBOARD 指标列 ==========")
for lb in d.get("leaderboards", []):
    print(f"--- leaderboard id={lb.get('id')} title={lb.get('title')} key={lb.get('key')}")
    for c in lb.get("columns", []):
        print("  col:", json.dumps(c, ensure_ascii=False)[:300])
