import requests, json

BASE = "https://www.codabench.org/api/competitions/17556"
s = requests.Session()
h = {"User-Agent": "Mozilla/5.0"}

def get(path):
    try:
        r = s.get(BASE + path, headers=h, timeout=40)
        return r.status_code, r.text
    except Exception as e:
        return "ERR", str(e)

print("========== 1. 比赛基本信息 ==========")
sc, txt = get("/")
if sc == 200:
    d = json.loads(txt)
    for k in ["id", "title", "subtitle", "description", "registration_start",
              "registration_end", "competition_start", "competition_end", "is_past_due"]:
        print(f"{k}: {d.get(k)}")
else:
    print(sc, txt[:300])

print("\n========== 2. Phases(阶段) ==========")
sc, txt = get("/phases/")
print("status", sc)
try:
    phases = json.loads(txt)
    if isinstance(phases, list):
        for ph in phases:
            print("-", json.dumps({k: ph.get(k) for k in ["id", "name", "start", "end", "is_scoring_only", "max_submissions", "max_submissions_per_day", "is_active"]}, ensure_ascii=False))
    else:
        print(str(phases)[:1500])
except Exception as e:
    print("parse fail:", e, txt[:300])

print("\n========== 3. Pages(页面/赛制说明) ==========")
sc, txt = get("/pages/")
print("status", sc)
try:
    pages = json.loads(txt)
    if isinstance(pages, list):
        for p in pages:
            print("-", json.dumps({k: p.get(k) for k in ["id", "title", "index", "html"]}, ensure_ascii=False)[:500])
    else:
        print(str(pages)[:1500])
except Exception as e:
    print("parse fail:", e, txt[:300])
