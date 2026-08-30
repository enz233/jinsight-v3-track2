import requests, json

H = {"User-Agent": "Mozilla/5.0"}
s = requests.Session()

def probe(url):
    try:
        r = s.get(url, headers=H, timeout=30)
        return r.status_code, r.text[:1200]
    except Exception as e:
        return "ERR", str(e)

print("=== leaderboard ===")
sc, txt = probe("https://www.codabench.org/api/competitions/17556/leaderboard/")
print("status", sc)
try:
    d = json.loads(txt)
    rows = d.get("results") if isinstance(d, dict) else d
    if isinstance(rows, list):
        print("记录数:", len(rows))
        for r in rows[:12]:
            print(" -", json.dumps(r.get("values", r), ensure_ascii=False)[:160])
    else:
        print(json.dumps(d, ensure_ascii=False)[:800])
except Exception:
    print("非JSON/需登录:", txt[:300])

print("\n=== phase 29258 详情 ===")
sc, txt = probe("https://www.codabench.org/api/phases/29258/")
print("status", sc)
try:
    d = json.loads(txt)
    for k in ["id", "name", "start", "end", "status"]:
        print(f"  {k}: {d.get(k)}")
    print("  data:", json.dumps(d.get("data"), ensure_ascii=False)[:600])
except Exception:
    print("非JSON/需登录:", txt[:300])

print("\n=== 测试集/数据公开下载探测 ===")
for u in [
    "https://www.codabench.org/api/competitions/17556/data/",
    "https://www.codabench.org/data/competitions/17556.zip",
    "https://www.codabench.org/api/phases/29258/data/",
]:
    sc, txt = probe(u)
    print(f"{sc}  {u[:70]} -> {txt[:120]!r}")
