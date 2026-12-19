#!/usr/bin/env python3
"""Auto-updates data.json: fits Dixon-Coles style models from football-data.co.uk,
builds fixtures, results, last matches and a rolling backtest. Runs in GitHub Actions."""
import io, json, math, os, sys, datetime as dt
import urllib.request
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from scipy.optimize import minimize

LEAGUES = ["E0", "SP1", "I1", "D1", "F1", "EGY", "KSA", "UCL", "UEL"]
BASE = "https://www.football-data.co.uk/"
OUT = "data.json"
XI, RIDGE, N = 0.0018, 1.0, 10          # time decay per day, ridge, goal grid
MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
WD = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

def decode(raw):
    try: return raw.decode("utf-8-sig")
    except UnicodeDecodeError: return raw.decode("latin-1")

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return decode(urllib.request.urlopen(req, timeout=60).read())

def seasons(today):
    y = today.year if today.month >= 7 else today.year - 1
    return [f"{(y-i)%100:02d}{(y-i+1)%100:02d}" for i in range(3)], dt.datetime(y, 7, 1)

def load_league(code, today):
    if code in X365: return load_x365(code, today)
    if code in ESPN_LEAGUES: return load_espn(code, today)
    frames = []
    for s in seasons(today)[0]:
        try:
            df = pd.read_csv(io.StringIO(get(f"{BASE}mmz4281/{s}/{code}.csv")), on_bad_lines="skip")
            df = df[["Date","HomeTeam","AwayTeam","FTHG","FTAG"]].dropna()
            try: df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
            except Exception: df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            frames.append(df.dropna())
        except Exception as e:
            print("skip", code, s, e)
    if not frames: return None
    d = pd.concat(frames).sort_values("Date").reset_index(drop=True)
    d["FTHG"] = d["FTHG"].astype(int); d["FTAG"] = d["FTAG"].astype(int)
    return d

def est_rho(lh, la, gh, ga, w):
    best, bl = 0.0, -1e18
    m00=(gh==0)&(ga==0); m01=(gh==0)&(ga==1); m10=(gh==1)&(ga==0); m11=(gh==1)&(ga==1)
    for r in np.arange(-0.3, 0.0501, 0.02):
        t = np.ones_like(lh)
        t[m00]=1-lh[m00]*la[m00]*r; t[m01]=1+lh[m01]*r; t[m10]=1+la[m10]*r; t[m11]=1-r
        if (t <= 0).any(): continue
        l = (w*np.log(t)).sum()
        if l > bl: bl, best = l, r
    return round(float(best), 2)

def fit(d, asof, xi=None, ridge=None):
    rg = RIDGE if ridge is None else ridge
    teams = sorted(set(d.HomeTeam) | set(d.AwayTeam)); ix = {t:i for i,t in enumerate(teams)}; T = len(teams)
    h = d.HomeTeam.map(ix).values; a = d.AwayTeam.map(ix).values
    gh = d.FTHG.values.astype(float); ga = d.FTAG.values.astype(float)
    w = np.exp(-(XI if xi is None else xi)*(asof - d.Date).dt.days.clip(lower=0).values)
    def f(p):
        mu, ha = p[0], p[1]; att = p[2:2+T]; de = p[2+T:]
        eh = mu+ha+att[h]+de[a]; ea = mu+att[a]+de[h]; lh = np.exp(eh); la = np.exp(ea)
        nll = -(w*(gh*eh-lh+ga*ea-la)).sum() + rg*((att**2).sum()+(de**2).sum())
        rh = w*(lh-gh); ra = w*(la-ga); g = np.zeros_like(p)
        g[0] = rh.sum()+ra.sum(); g[1] = rh.sum()
        np.add.at(g, 2+h, rh); np.add.at(g, 2+a, ra); np.add.at(g, 2+T+a, rh); np.add.at(g, 2+T+h, ra)
        g[2:2+T] += 2*rg*att; g[2+T:] += 2*rg*de
        return nll, g
    p0 = np.zeros(2+2*T); p0[0] = math.log(max(0.5, (gh.mean()+ga.mean())/2))
    r = minimize(f, p0, jac=True, method="L-BFGS-B", options={"maxiter": 300})
    mu, ha = r.x[0], r.x[1]; att = r.x[2:2+T].copy(); de = r.x[2+T:].copy()
    mu += att.mean() + de.mean(); att -= att.mean(); de -= de.mean()
    lh = np.exp(mu+ha+att[h]+de[a]); la = np.exp(mu+att[a]+de[h])
    n = {t: int(((d.HomeTeam==t)|(d.AwayTeam==t)).sum()) for t in teams}
    return {"mu": float(mu), "ha": float(ha), "rho": est_rho(lh, la, gh, ga, w),
            "att": dict(zip(teams, att)), "def": dict(zip(teams, de)), "n": n}

SWC = 10                                              # must equal SWC in index.html, otherwise the backtest scores different numbers than the app shows
def sw(n): return min(1.0, (n/(n+SWC))/0.75)          # small-sample shrinkage, identical to the app

def grid(lh, la, rho):
    k = np.arange(N); lg = np.array([math.lgamma(i+1) for i in k])
    p = np.exp(-lh+k*np.log(lh)-lg); q = np.exp(-la+k*np.log(la)-lg); M = np.outer(p, q)
    M[0,0]*=max(1-lh*la*rho,0.0); M[0,1]*=max(1+lh*rho,0.0); M[1,0]*=max(1+la*rho,0.0); M[1,1]*=max(1-rho,0.0)
    return M / M.sum()

def wdl(lh, la, rho):
    M = grid(lh, la, rho); w = np.tril(M,-1).sum(); dr = np.trace(M)
    return w, dr, 1-w-dr

def lams(m, ht, at, k=1.0):
    if ht not in m["att"] or at not in m["att"]: return None
    sh, sa = sw(m["n"][ht]), sw(m["n"][at])
    return (math.exp(m["mu"]+m["ha"]+(m["att"][ht]*sh+m["def"][at]*sa)*k),
            math.exp(m["mu"]+(m["att"][at]*sa+m["def"][ht]*sh)*k))

def predict(m, ht, at):
    L = lams(m, ht, at)
    return None if L is None else wdl(L[0], L[1], m["rho"])

def rps(p, y):
    o = [0,0,0]; o[y] = 1
    return 0.5*((p[0]-o[0])**2 + (p[0]+p[1]-o[0]-o[1])**2)

S = np.add.outer(np.arange(N), np.arange(N))
CONF_EDGES = [0.0, 0.45, 0.55, 0.65, 1.01]      # 1X2 top-probability buckets
DC_EDGES = [0.0, 0.65, 0.75, 0.85, 1.01]        # double-chance buckets

def bucket(edges, v):
    for i in range(len(edges)-1):
        if edges[i] <= v < edges[i+1]: return i
    return len(edges)-2

XIS = [0.0, 0.0001, 0.0003, 0.0006, 0.0010, 0.0018, 0.0030]      # time-decay candidates (per day); the the second run picked 0.0003 = lower edge again, so 0 and 0.0001 (almost no decay) were added
KS = [0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50]   # global strength scale (<1 = less extreme probabilities); the app clamps k to 0.6-2.0; last run picked 1.30 = old upper edge
RIDGES = [0.40, 1.00, 2.00, 4.00]          # ridge strength on attack/defence; the last run picked 1.00 = old upper edge, so higher values were added (0.15 never won)
DEFAULT = (0.0018, 1.00, 1.00)       # (xi, ridge, k)
DEFCFG = {"xi": 0.0018, "ridge": 1.0, "k": 1.0}

def backtest(data, today, weeks=16, min_train=300):
    """Fit once per (week, league, xi); score each (xi, k); keep the best only if it beats the default by a margin."""
    pack = {(xi, rg): [] for xi in XIS for rg in RIDGES}; W = {}
    for wk in range(weeks, 0, -1):
        end = today - dt.timedelta(days=7*(wk-1)); start = end - dt.timedelta(days=7)
        for code, d in data.items():
            tr = d[d.Date < start]; te = d[(d.Date >= start) & (d.Date < end)]
            if len(te) == 0 or len(tr) < min_train: continue
            fr = [(tr.FTHG>tr.FTAG).mean(), (tr.FTHG==tr.FTAG).mean(), (tr.FTHG<tr.FTAG).mean()]
            for xi in XIS:
                for rg in RIDGES: pack[(xi, rg)].append((wk, fit(tr, start, xi, rg), te, fr))
    def yof(r): return 0 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 2
    def score(xi, rg, k):
        R = n = 0
        for wk, m, te, fr in pack[(xi, rg)]:
            for r in te.itertuples():
                L = lams(m, r.HomeTeam, r.AwayTeam, k)
                if L is None: continue
                R += rps(wdl(L[0], L[1], m["rho"]), yof(r)); n += 1
        return R/n if n else None
    sc = {(xi, rg, k): score(xi, rg, k) for xi in XIS for rg in RIDGES for k in KS}
    ds = sc.get(DEFAULT)
    ok = [(v, c) for c, v in sc.items() if v is not None]
    if not ok: return None, dict(DEFCFG)
    bv, bc = min(ok)
    if ds is None or bv > ds - 0.001: bc = DEFAULT          # not clearly better: keep the default
    xi, rg, k = bc
    edge = [nm for nm, v, g in (("xi", xi, XIS), ("ridge", rg, RIDGES), ("k", k, KS)) if v in (min(g), max(g))]
    print("tuning result:", bc, "| default score:", ds, "| best score:", bv, "| at grid edge:", edge or "none")
    hits = n = 0; R = B = 0.0; byw = {}
    cf = [[0,0] for _ in CONF_EDGES[:-1]]; dcf = [[0,0] for _ in DC_EDGES[:-1]]
    mk = {q: [0,0] for q in ("dc","o15","o25","btts")}
    for wk, m, te, fr in pack[(xi, rg)]:
        wh = wn = 0
        for r in te.itertuples():
            L = lams(m, r.HomeTeam, r.AwayTeam, k)
            if L is None: continue
            M = grid(L[0], L[1], m["rho"]); w = np.tril(M,-1).sum(); dr = np.trace(M); p = (w, dr, 1-w-dr); y = yof(r)
            ok1 = int(np.argmax(p) == y); wh += ok1; wn += 1; hits += ok1; n += 1; R += rps(p, y); B += rps(fr, y)
            i = bucket(CONF_EDGES, max(p)); cf[i][0] += 1; cf[i][1] += ok1
            pairs = [p[0]+p[1], p[0]+p[2], p[1]+p[2]]; j = int(np.argmax(pairs))
            okdc = int(y in ((0,1),(0,2),(1,2))[j]); mk["dc"][0] += 1; mk["dc"][1] += okdc
            i = bucket(DC_EDGES, pairs[j]); dcf[i][0] += 1; dcf[i][1] += okdc
            g = int(r.FTHG + r.FTAG)
            for name, pr_, real in (("o15", M[S>=2].sum(), g>=2), ("o25", M[S>=3].sum(), g>=3), ("btts", M[1:,1:].sum(), r.FTHG>0 and r.FTAG>0)):
                mk[name][0] += 1; mk[name][1] += int((pr_ > 0.5) == bool(real))
        a_, b_ = byw.get(wk, (0, 0)); byw[wk] = (a_+wh, b_+wn)
    Wk = [{"acc": round(a/b, 3)} for wk, (a, b) in sorted(byw.items(), reverse=True) if b >= 10]
    if not n: return None, {"xi": xi, "ridge": rg, "k": k}
    tbl = lambda E, A: [{"lo": E[i], "hi": min(E[i+1], 1.0), "n": a[0], "acc": round(a[1]/a[0], 3) if a[0] else None} for i, a in enumerate(A)]
    return ({"n": n, "acc": round(hits/n, 3), "rps": round(R/n, 4), "base_rps": round(B/n, 4), "rps_default": round(ds, 4) if ds else None,
             "tuned": bc != DEFAULT, "weeks": Wk, "conf": tbl(CONF_EDGES, cf), "dc_conf": tbl(DC_EDGES, dcf),
             "mkts": {q: {"n": v[0], "acc": round(v[1]/v[0], 3)} for q, v in mk.items() if v[0]}}, {"xi": xi, "ridge": rg, "k": k})

KO = {}


# ---------------- Extra leagues via ESPN public API (one request per day) ----------------
# code -> (ESPN slug to try first, prefix used to search ESPN's league list if that slug fails)
import time, urllib.error
from concurrent.futures import ThreadPoolExecutor
ESPN_LEAGUES = {"KSA": ("ksa.1", "ksa"), "UCL": ("uefa.champions", "uefa.champions"), "UEL": ("uefa.europa", "uefa.europa")}
ESPN_ROOT = "https://site.api.espn.com/apis/site/v2/sports/soccer/"
HISTORY_DAYS = 540                      # first run: how far back to fetch (later runs only fetch the last few days)
_SLUG, _ALL, _OLD_XH, _NEW_XH, _ERR = {}, [], {}, {}, []

def espn_probe(slug):
    """True if ESPN answers for this slug. Some leagues (e.g. egy.1) reject the date-less scoreboard, so also try dated requests."""
    d = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    urls = [f"{ESPN_ROOT}{slug}/scoreboard?dates={(d - dt.timedelta(days=n)):%Y%m%d}" for n in (0, 14, 60)] + [f"{ESPN_ROOT}{slug}/scoreboard"]
    for u in urls:
        try: get(u); return True
        except Exception as e: print("espn probe failed:", u[len(ESPN_ROOT):], e)
    return False

def espn_slug(code):
    if code in _SLUG: return _SLUG[code]
    first, prefix = ESPN_LEAGUES[code]; _SLUG[code] = None
    if espn_probe(first): _SLUG[code] = first; print(code, "espn slug ok:", first); return first
    try:
        if not _ALL:
            j = json.loads(get("https://sports.core.api.espn.com/v2/sports/soccer/leagues?limit=1000"))
            _ALL.extend(it.get("$ref", "").split("/leagues/")[-1].split("?")[0] for it in j.get("items", []))
        found = [x for x in _ALL if x.lower().startswith(prefix)]; print(code, "espn leagues found:", found)
        for c in found:
            if espn_probe(c): _SLUG[code] = c; print(code, "espn slug ok:", c); return c
    except Exception as e: print(code, "espn league list failed:", e)
    return None

def espn_day(slug, day):
    """Events of one day (None if the request failed)."""
    url = f"{ESPN_ROOT}{slug}/scoreboard?dates={day:%Y%m%d}"
    for i in range(3):
        try: return json.loads(get(url)).get("events", []) or []
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and i < 2: time.sleep(2 * (i + 1)); continue
            _ERR.append(f"HTTP {e.code}"); return None
        except Exception as e:
            if i < 2: time.sleep(1); continue
            _ERR.append(str(e)[:60]); return None

def espn_days(code, slug, days):
    del _ERR[:]
    with ThreadPoolExecutor(12) as ex: res = list(ex.map(lambda d: espn_day(slug, d), days))
    bad = sum(1 for r in res if r is None)
    print(code, f"espn days requested: {len(days)}, failed: {bad}", ("| first error: " + _ERR[0]) if _ERR else "")
    return [e for r in res if r for e in r]

def espn_rows(ev):
    c = (ev.get("competitions") or [{}])[0]; tm = c.get("competitors") or []
    h = next((x for x in tm if x.get("homeAway") == "home"), None); a = next((x for x in tm if x.get("homeAway") == "away"), None)
    if not h or not a: return None
    nm = lambda x: (x.get("team") or {}).get("shortDisplayName") or (x.get("team") or {}).get("displayName")
    st = (ev.get("status") or {}).get("type") or {}
    bad = any(w in str(st.get("name", "")).upper() for w in ("POSTPONED", "CANCEL", "ABANDON", "SUSPEND"))
    return nm(h), nm(a), h.get("score"), a.get("score"), bool(st.get("completed")), ev.get("date"), bad

def xh_pack(rows):
    teams = sorted({r[1] for r in rows} | {r[2] for r in rows}); ix = {t: i for i, t in enumerate(teams)}
    return {"t": teams, "m": [[r[0], ix[r[1]], ix[r[2]], r[3], r[4]] for r in rows]}

def xh_unpack(x):
    if not x or not x.get("m"): return []
    T = x["t"]; return [(m[0], T[m[1]], T[m[2]], int(m[3]), int(m[4])) for m in x["m"]]

def in_season(d):                       # skip the summer gap (Jun 8 - Jul 31): no matches, saves requests
    return not ((d.month == 6 and d.day >= 8) or d.month == 7)

def load_espn(code, today):
    slug = espn_slug(code); old = xh_unpack(_OLD_XH.get(code))
    rows = {(r[0], r[1], r[2]): r for r in old}
    if slug:
        start = (dt.datetime.strptime(max(r[0] for r in old), "%Y-%m-%d") - dt.timedelta(days=5)) if old else today - dt.timedelta(days=HISTORY_DAYS)
        days = [start + dt.timedelta(days=i) for i in range((today - start).days + 1)]
        for ev in espn_days(code, slug, [d for d in days if in_season(d)]):
            r = espn_rows(ev)
            if not r or not r[0] or not r[1] or not r[4] or r[6] or r[2] in (None, "") or r[3] in (None, ""): continue
            try: day = str(ev.get("date"))[:10]; rows[(day, r[0], r[1])] = (day, r[0], r[1], int(r[2]), int(r[3]))
            except Exception: continue
    keep = sorted(rows.values(), key=lambda r: r[0])
    cut = (today - dt.timedelta(days=1100)).strftime("%Y-%m-%d"); keep = [r for r in keep if r[0] >= cut]
    print(code, "matches loaded:", len(keep), "(from cache:", len(old), ")")
    if not keep: return None
    _NEW_XH[code] = xh_pack(keep)
    d = pd.DataFrame(keep, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]); d["Date"] = pd.to_datetime(d["Date"])
    return d.sort_values("Date").reset_index(drop=True)

def espn_fixtures(code, today):
    slug = espn_slug(code)
    if not slug: return []
    out, seen = [], set()
    for ev in espn_days(code, slug, [today + dt.timedelta(days=i) for i in range(15)]):
        r = espn_rows(ev)
        if not r or not r[0] or not r[1] or r[4] or r[6]: continue
        try: u = pd.to_datetime(r[5]).tz_localize(None).to_pydatetime()
        except Exception: continue
        if u < today - dt.timedelta(hours=3) or (r[0], r[1], u) in seen: continue
        seen.add((r[0], r[1], u))
        t = u.replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("Africa/Cairo")).replace(tzinfo=None)
        KO[(code, r[0], r[1])] = u
        out.append((t, [code, f"{WD[t.weekday()]} {t.day} {MON[t.month-1]} {t:%H:%M}", r[0], r[1]]))
    print(code, "fixtures:", len(out)); return out

# ---------------- Egyptian league via 365Scores public web API (ESPN has no data for it) ----------------
X365 = {"EGY": 552}
X365_ROOT = "https://webws.365scores.com"
X365_Q = "appTypeId=5&langId=1&timezoneName=Africa/Cairo&userCountryId=21&showOdds=false"
EGY_ALIAS = {
    "al ahly": "Al Ahly", "ahly": "Al Ahly", "zamalek": "Zamalek", "pyramids": "Pyramids", "al masry": "Al Masry", "masry": "Al Masry", "el masry": "Al Masry",
    "al ittihad alexandria": "Al Ittihad", "ittihad alexandria": "Al Ittihad", "al ittihad al sakandary": "Al Ittihad", "al ittihad": "Al Ittihad", "ittihad": "Al Ittihad",
    "ismaily": "Ismaily", "al ismaily": "Ismaily", "ceramica cleopatra": "Ceramica Cleopatra", "modern sport": "Modern Sport", "modern future": "Modern Future", "future": "Future FC",
    "enppi": "ENPPI", "eastern company": "ENPPI", "al sharqiya enppi": "ENPPI", "eastern enppi": "ENPPI", "smouha": "Smouha", "zed": "Zed",
    "al mokawloon al arab": "Al Mokawloon", "arab contractors": "Al Mokawloon", "al mokawloon": "Al Mokawloon", "pharco": "Pharco", "petrojet": "Petrojet", "suez petrojet": "Petrojet",
    "national bank of egypt": "National Bank of Egypt", "nbe": "National Bank of Egypt", "nbe club": "National Bank of Egypt", "el gouna": "El Gouna", "gouna": "El Gouna",
    "haras el hodoud": "Haras El Hodoud", "haras el-hodoud": "Haras El Hodoud", "ghazl el mahalla": "Ghazl El Mahalla", "ghazl el-mehalla": "Ghazl El Mahalla", "ghazl el mehalla": "Ghazl El Mahalla",
    "tala'ea el gaish": "Tala'ea El-Gaish", "tala'ea el-gaish": "Tala'ea El-Gaish", "el geish": "Tala'ea El-Gaish", "el gaish": "Tala'ea El-Gaish",
    "telephonat beni suef": "Telephonat Beni Suef", "kahrabaa ismailia": "Kahrabaa Ismailia", "el entag el harby": "El Entag El Harby", "baladiyat el mahalla": "Baladiyat El Mahalla",
    "asyut petroleum": "Asyut Petroleum", "abu qir fertilizers": "Abu Qair Semad", "abu qair semad": "Abu Qair Semad", "canal": "Canal SC",
}

def egy_name(n):
    n = (n or "").strip(); k = n.lower()
    for _ in range(3):
        for suf in (" sc", " fc", " club"):
            if k.endswith(suf): k = k[:-len(suf)].strip(); n = n[:-len(suf)].strip()
    return EGY_ALIAS.get(k, n)

def x365_get(path):
    url = path if path.startswith("http") else X365_ROOT + path
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Origin": "https://www.365scores.com", "Referer": "https://www.365scores.com/", "Accept": "application/json"}
    for i in range(3):
        try: return json.loads(decode(urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60).read()))
        except Exception as e:
            if i < 2: time.sleep(2 * (i + 1)); continue
            raise

def x365_parse(g):
    """-> (home, away, home_score, away_score, finished, kickoff_utc_naive, bad) or None"""
    hc, ac = g.get("homeCompetitor") or {}, g.get("awayCompetitor") or {}
    h, a = egy_name(hc.get("name")), egy_name(ac.get("name"))
    if not h or not a: return None
    try:
        u = dt.datetime.fromisoformat(str(g.get("startTime")).replace("Z", "+00:00"))
        if u.tzinfo: u = u.astimezone(dt.timezone.utc).replace(tzinfo=None)
    except Exception: return None
    st = str(g.get("statusText", "")).lower()
    bad = any(w in st for w in ("postpon", "cancel", "abandon", "suspend"))
    hs, as_ = hc.get("score"), ac.get("score")
    ok = g.get("statusGroup") == 4 and hs is not None and as_ is not None and float(hs) >= 0 and float(as_) >= 0
    return h, a, hs, as_, ok, u, bad, g.get("competitionId")

def x365_diag(code, what, games):
    from collections import Counter
    c = Counter((g.get("competitionId"), g.get("competitionDisplayName")) for g in games)
    print(code, "365", what, "competitions in response:", c.most_common(4))

def load_x365(code, today):
    cid = X365[code]; _OLD_XH.pop(code, None)      # drop the early wrong cache (it held other leagues' matches)
    xk = code + "365"; old = xh_unpack(_OLD_XH.get(xk)); rows = {(r[0], r[1], r[2]): r for r in old}
    start = (dt.datetime.strptime(max(r[0] for r in old), "%Y-%m-%d") - dt.timedelta(days=5)) if old else today - dt.timedelta(days=HISTORY_DAYS)
    cut_s = start.strftime("%Y-%m-%d"); first = None
    for key in ("nextPage", "previousPage"):          # we don't know which one goes back in time, so try both
        url = f"/web/games/results/?{X365_Q}&competitions={cid}" if first is None else (first.get("paging") or {}).get(key); earliest = None
        for page in range(40):
            if not url: break
            try: j = x365_get(url)
            except Exception as e: print(code, "365 results failed:", str(e)[:80]); break
            if first is None: first = j; x365_diag(code, "results", j.get("games") or [])
            games = j.get("games") or []; days = []
            for g in games:
                r = x365_parse(g)
                if not r or not r[4] or r[6] or r[7] not in (None, cid): continue
                day = r[5].strftime("%Y-%m-%d"); days.append(day); rows[(day, r[0], r[1])] = (day, r[0], r[1], int(float(r[2])), int(float(r[3])))
            pmin = min(days) if days else None
            print(code, "365", key, "page", page, "games:", len(games), "ours finished:", len(days), "oldest:", pmin)
            if pmin is None or (earliest is not None and pmin >= earliest) or pmin < cut_s: break
            earliest = pmin; url = (j.get("paging") or {}).get(key)
    keep = sorted(rows.values(), key=lambda r: r[0])
    cut = (today - dt.timedelta(days=1100)).strftime("%Y-%m-%d"); keep = [r for r in keep if r[0] >= cut]
    print(code, "matches loaded:", len(keep), "(from cache:", len(old), ")")
    if not keep: return None
    _NEW_XH[xk] = xh_pack(keep)
    d = pd.DataFrame(keep, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]); d["Date"] = pd.to_datetime(d["Date"])
    return d.sort_values("Date").reset_index(drop=True)

def x365_fixtures(code, today):
    cid = X365[code]; url = f"/web/games/fixtures/?{X365_Q}&competitions={cid}"; out, seen, latest = [], set(), None
    for page in range(4):
        try: j = x365_get(url)
        except Exception as e: print(code, "365 fixtures request failed:", str(e)[:80]); break
        games = j.get("games") or []; pmax = None
        if page == 0: x365_diag(code, "fixtures", games)
        for g in games:
            r = x365_parse(g)
            if not r or r[4] or r[6] or r[7] not in (None, cid): continue
            u = r[5]; pmax = u if pmax is None or u > pmax else pmax
            if u < today - dt.timedelta(hours=3) or u > today + dt.timedelta(days=15) or (r[0], r[1], u) in seen: continue
            seen.add((r[0], r[1], u))
            t = u.replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("Africa/Cairo")).replace(tzinfo=None)
            KO[(code, r[0], r[1])] = u
            out.append((t, [code, f"{WD[t.weekday()]} {t.day} {MON[t.month-1]} {t:%H:%M}", r[0], r[1]]))
        print(code, "365 fixtures page", page, "games:", len(games), "ours so far:", len(out))
        if pmax is None or (latest is not None and pmax <= latest) or pmax > today + dt.timedelta(days=15): break
        latest = pmax; url = (j.get("paging") or {}).get("nextPage")
        if not url: break
    print(code, "fixtures:", len(out)); return out


# ---------------- Big-five fixtures via ESPN (football-data's fixtures.csv only lists ~1 round, often stale) ----------------
import re, unicodedata, difflib
BIG5_ESPN = {"E0": "eng.1", "SP1": "esp.1", "I1": "ita.1", "D1": "ger.1", "F1": "fra.1"}
BIG5_ALIAS = {
    "manchester united": "Man United", "man utd": "Man United", "manchester city": "Man City", "newcastle united": "Newcastle",
    "nottingham forest": "Nott'm Forest", "nottm forest": "Nott'm Forest", "tottenham hotspur": "Tottenham", "spurs": "Tottenham",
    "wolverhampton wanderers": "Wolves", "brighton hove albion": "Brighton", "west ham united": "West Ham", "leeds united": "Leeds",
    "ipswich town": "Ipswich", "hull city": "Hull", "coventry city": "Coventry",
    "atletico madrid": "Ath Madrid", "atletico": "Ath Madrid", "athletic club": "Ath Bilbao", "athletic bilbao": "Ath Bilbao",
    "real sociedad": "Sociedad", "rayo vallecano": "Vallecano", "celta vigo": "Celta", "espanyol": "Espanol",
    "deportivo la coruna": "La Coruna", "racing santander": "Santander", "real racing club": "Santander",
    "inter milan": "Inter", "internazionale": "Inter", "hellas verona": "Verona",
    "borussia dortmund": "Dortmund", "eintracht frankfurt": "Ein Frankfurt", "frankfurt": "Ein Frankfurt",
    "borussia monchengladbach": "M'gladbach", "gladbach": "M'gladbach", "bayer leverkusen": "Leverkusen", "vfb stuttgart": "Stuttgart",
    "bayern": "Bayern Munich", "paris saint germain": "Paris SG", "psg": "Paris SG", "olympique marseille": "Marseille",
    "c palace": "Crystal Palace", "athletic": "Ath Bilbao", "deportivo": "La Coruna", "racing": "Santander", "rayo": "Vallecano",
    "cologne": "FC Koln", "koln": "FC Koln", "1 fc koln": "FC Koln",
    "olympique lyonnais": "Lyon", "stade rennais": "Rennes", "stade brestois": "Brest", "losc lille": "Lille", "lille osc": "Lille",
}

def _norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b(fc|afc|cf|sc|ac|as|ss|us|ssc|rc|rcd|ud|1|04|05|1913|calcio)\b", " ", s)
    return " ".join(s.split())

def map_team(name, known):
    """ESPN team name -> the name used in football-data (None if no safe match)."""
    if name in known: return name
    n = _norm(name); idx = {_norm(k): k for k in known}
    if n in idx: return idx[n]
    a = BIG5_ALIAS.get(n)
    if a in known: return a
    c = [k for nk, k in idx.items() if nk and (nk in n or n in nk)]
    if len(c) == 1: return c[0]
    m = difflib.get_close_matches(n, list(idx), n=1, cutoff=0.82)
    return idx[m[0]] if m else None

def big5_espn_fixtures(today, known, have):
    out = []
    for code, slug in BIG5_ESPN.items():
        kn = set(known.get(code) or [])
        if not kn: print(code, "big5 espn: no known teams yet, skipped"); continue
        added, miss, seen = 0, set(), set()
        for ev in espn_days(code, slug, [today + dt.timedelta(days=i) for i in range(15)]):
            r = espn_rows(ev)
            if not r or not r[0] or not r[1] or r[4] or r[6]: continue
            h, a = map_team(r[0], kn), map_team(r[1], kn)
            if not h or not a:
                miss |= {x for x, y in ((r[0], h), (r[1], a)) if not y}; continue
            try: u = pd.to_datetime(r[5]).tz_localize(None).to_pydatetime()
            except Exception: continue
            if u < today - dt.timedelta(hours=3) or (code, h, a) in have or (code, h, a) in seen: continue
            seen.add((code, h, a))
            t = u.replace(tzinfo=dt.timezone.utc).astimezone(ZoneInfo("Africa/Cairo")).replace(tzinfo=None)
            KO[(code, h, a)] = u
            out.append((t, [code, f"{WD[t.weekday()]} {t.day} {MON[t.month-1]} {t:%H:%M}", h, a])); added += 1
        print(code, "big5 espn fixtures added:", added, "| unmatched names:", sorted(miss) or "none")
    return out

def fixtures(today, known=None):
    df = pd.read_csv(io.StringIO(get(BASE+"fixtures.csv")), on_bad_lines="skip")
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    if "Div" not in df.columns:
        print("fixtures columns:", list(df.columns)[:8]); df = df.rename(columns={df.columns[0]: "Div"})
    n0 = len(df); df = df[df["Div"].isin(LEAGUES)].dropna(subset=["Date","HomeTeam","AwayTeam"]); out = []; print("fixtures.csv rows:", n0, "ours:", len(df))
    for r in df.to_dict("records"):
        tm = r.get("Time") if isinstance(r.get("Time"), str) else "15:00"; d = None
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%y %H:%M"):
            try: d = dt.datetime.strptime(f"{r['Date']} {tm}", fmt); break
            except ValueError: pass
        if d is None: continue
        t = d.replace(tzinfo=ZoneInfo("Europe/London")).astimezone(ZoneInfo("Africa/Cairo")).replace(tzinfo=None)
        KO[(r["Div"], r["HomeTeam"], r["AwayTeam"])] = d.replace(tzinfo=ZoneInfo("Europe/London")).astimezone(dt.timezone.utc).replace(tzinfo=None)
        if t.date() < today.date() or t.date() > today.date()+dt.timedelta(days=14): continue
        out.append((t, [r["Div"], f"{WD[t.weekday()]} {t.day} {MON[t.month-1]} {t:%H:%M}", r["HomeTeam"], r["AwayTeam"]]))
    for _c in ESPN_LEAGUES:
        try: out += espn_fixtures(_c, today)
        except Exception as e: print(_c, "fixtures failed:", e)
    try: out += big5_espn_fixtures(today, known or {}, {(f[0], f[2], f[3]) for _, f in out})
    except Exception as e: print("big5 espn fixtures failed:", e)
    for _c in X365:
        try: out += x365_fixtures(_c, today)
        except Exception as e: print(_c, "365 fixtures failed:", e)
    out.sort(key=lambda x: x[0]); print("fixtures kept:", len(out)); return [x[1] for x in out]

HA_CAP = {"UCL": 0.15, "UEL": 0.12}; HA_CAP_DEFAULT = 0.22   # max home advantage (log goals)

def build_league(code, d, today, fix_teams):
    m = fit(d, today); start = seasons(today)[1]
    cur = (set(d[d.Date >= start].HomeTeam) | set(d[d.Date >= start].AwayTeam) | fix_teams) & set(m["att"])
    form, last = {}, {}
    for t in cur:
        g = d[(d.HomeTeam==t)|(d.AwayTeam==t)].sort_values("Date")
        rows = []
        for r in g.itertuples():
            home = r.HomeTeam == t; gf, ga = (r.FTHG, r.FTAG) if home else (r.FTAG, r.FTHG)
            rows.append((r.AwayTeam if home else r.HomeTeam, "H" if home else "A", int(gf), int(ga), r.Date.strftime("%Y-%m-%d")))
        form[t] = "".join("W" if x[2]>x[3] else "D" if x[2]==x[3] else "L" for x in rows[-5:])
        last[t] = [list(x) for x in rows[::-1][:10]]
    teams = {t: [round(m["att"][t],3), round(m["def"][t],3), form[t], m["n"][t]] for t in cur}
    res = {f"{code}|{r.HomeTeam}|{r.AwayTeam}": [int(r.FTHG), int(r.FTAG)]
           for r in d[d.Date >= today-dt.timedelta(days=21)].itertuples()}
    ha = min(m["ha"], HA_CAP.get(code, HA_CAP_DEFAULT))
    return {"mu": round(m["mu"],4), "ha": round(ha,4), "rho": m["rho"], "teams": teams}, last, res


def blk_pred(blk, h, a, k):
    T = blk["teams"]
    if h not in T or a not in T: return None
    sh, sa = sw(T[h][3]), sw(T[a][3])
    lh = math.exp(blk["mu"]+blk["ha"]+(T[h][0]*sh+T[a][1]*sa)*k); la = math.exp(blk["mu"]+(T[a][0]*sa+T[h][1]*sh)*k)
    M = grid(lh, la, blk["rho"]); w = float(np.tril(M,-1).sum()); dr = float(np.trace(M))
    return [round(w,4), round(dr,4), round(1-w-dr,4)], round(float(M[S>=3].sum()),4), round(float(M[1:,1:].sum()),4)

def new_agg():
    return {"n": 0, "hits": 0, "br": 0.0, "conf": [[0,0] for _ in CONF_EDGES[:-1]], "dc": [0,0], "o25": [0,0], "bt": [0,0], "lg": {}}

def agg_add(A, e):
    p, r = e["p"], e["r"]; y = 0 if r[0] > r[1] else 1 if r[0] == r[1] else 2; ok = int(int(np.argmax(p)) == y)
    A["n"] += 1; A["hits"] += ok; A["br"] += sum((p[i] - (1 if i == y else 0))**2 for i in range(3))
    i = bucket(CONF_EDGES, max(p)); A["conf"][i][0] += 1; A["conf"][i][1] += ok
    pairs = [p[0]+p[1], p[0]+p[2], p[1]+p[2]]; j = int(np.argmax(pairs))
    A["dc"][0] += 1; A["dc"][1] += int(y in ((0,1),(0,2),(1,2))[j])
    g = r[0] + r[1]; A["o25"][0] += 1; A["o25"][1] += int((e["o25"] > 0.5) == (g >= 3))
    A["bt"][0] += 1; A["bt"][1] += int((e["bt"] > 0.5) == (r[0] > 0 and r[1] > 0))
    lg = A["lg"].setdefault(e["f"][0], [0,0]); lg[0] += 1; lg[1] += ok

def agg_stats(A):
    n = A["n"]; f = lambda c: {"n": c[0], "acc": round(c[1]/c[0], 3) if c[0] else None}
    return {"n": n, "hits": A["hits"], "acc": round(A["hits"]/n, 3) if n else None, "brier": round(A["br"]/n, 3) if n else None,
            "conf": [{"lo": CONF_EDGES[i], "hi": min(CONF_EDGES[i+1], 1.0), "n": c[0], "acc": round(c[1]/c[0], 3) if c[0] else None} for i, c in enumerate(A["conf"])],
            "mkts": {"dc": f(A["dc"]), "o25": f(A["o25"]), "btts": f(A["bt"])}, "lg": {k: f(v) for k, v in A["lg"].items()}}

def log_update(old, out, data, fx, cfg, today):
    """Freeze each prediction before kickoff, attach the real result afterwards, and keep running statistics."""
    L = old or {}
    O = L.get("open", {}); A = L.get("agg") or new_agg(); R = L.get("recent", []); since = L.get("since")
    sc = seasons(today)[0][0]
    for f in fx:                                    # 1) record new upcoming matches (prediction is frozen now)
        code, h, a = f[0], f[2], f[3]; ko = KO.get((code, h, a))
        if not ko or ko <= today or code not in out: continue
        key = f"{code}|{h}|{a}|{sc}"
        if key in O: continue
        pr_ = blk_pred(out[code], h, a, cfg["k"])
        if pr_ is None: continue
        O[key] = {"f": f, "ko": ko.strftime("%Y-%m-%dT%H:%MZ"), "p": pr_[0], "o25": pr_[1], "bt": pr_[2]}
        since = since or ko.strftime("%Y-%m-%d")
    for key in list(O):                             # 2) attach results of finished matches
        e = O[key]; ko = dt.datetime.strptime(e["ko"], "%Y-%m-%dT%H:%MZ"); d = data.get(e["f"][0])
        if ko > today: continue
        if (today - ko).days > 30: del O[key]; continue          # postponed or never found: drop quietly
        if d is None: continue
        day = pd.Timestamp(ko.date())
        rows = d[(d.HomeTeam == e["f"][2]) & (d.AwayTeam == e["f"][3]) & (d.Date >= day - pd.Timedelta(days=1)) & (d.Date <= day + pd.Timedelta(days=5))]
        if len(rows):
            r0 = rows.iloc[0]; e["r"] = [int(r0.FTHG), int(r0.FTAG)]; agg_add(A, e); R.insert(0, e); del O[key]
    R = sorted(R, key=lambda e: e["ko"], reverse=True)[:40]
    return {"open": O, "agg": A, "recent": R, "since": since, "pending": len(O), "stats": agg_stats(A)}

def main():
    today = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    old = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    _OLD_XH.update(old.get("_xh") or {})
    known = {c: list((old.get(c) or {}).get("teams", {}).keys()) for c in BIG5_ESPN}
    try: fx = fixtures(today, known)
    except Exception as e: print("fixtures failed:", e); fx = old.get("_fix", [])
    data = {}
    for code in LEAGUES:
        d = load_league(code, today)
        if d is not None and len(d) >= 200: data[code] = d
    if not data: sys.exit("no league updated; keeping old data.json")
    bt, cfg = None, dict(DEFCFG)
    try: bt, cfg = backtest(data, today)
    except Exception as e: print("backtest failed:", e)
    print("model config:", cfg, "| tuned:", bool(bt and bt.get("tuned")))
    globals()["XI"] = cfg["xi"]; globals()["RIDGE"] = cfg.get("ridge", RIDGE)
    out, last, res = {}, {}, {}
    for code in LEAGUES:
        if code not in data:
            if code in old: out[code] = old[code]
            continue
        ft = {x for f in fx if f[0]==code for x in (f[2], f[3])}
        out[code], l, r = build_league(code, data[code], today, ft); last.update(l); res.update(r)
        print(code, "teams", len(out[code]["teams"]), "rho", out[code]["rho"])
    out["_fix"] = fx or old.get("_fix", []); out["_last"] = last; out["_res"] = res; out["_cfg"] = cfg
    out["_xh"] = {**{k: v for k, v in _OLD_XH.items() if k not in _NEW_XH}, **_NEW_XH}      # compact match history of the extra leagues
    try: out["_log"] = log_update(old.get("_log"), out, data, fx, cfg, today)
    except Exception as e:
        print("log failed:", e); out["_log"] = old.get("_log")
    if bt: out["_bt"] = bt
    elif "_bt" in old: out["_bt"] = old["_bt"]
    strip = lambda j: {k: v for k, v in j.items() if k != "_ts"}
    print("data unchanged, refreshing timestamp only" if strip(out) == strip(old) else "data changed")
    out["_ts"] = today.strftime("%Y-%m-%dT%H:%M:%SZ")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("data.json written")

if __name__ == "__main__": main()
