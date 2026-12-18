"""Entrena varios modelos, los prueba con partidos recientes (walk-forward, sin ver el resultado),
elige el mejor con un tramo y lo califica en otro tramo que no uso para elegir,
registra cada predicción antes del partido y la califica cuando termina."""
import json, warnings
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
HIST = DATA / "historial_predicciones.csv"
NOMBRES = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1"}
BASE = ["elo_d", "elo_h", "elo_a", "ppg_d", "pos_d", "gd_d", "form_pts_d", "form_gf_d", "form_ga_d",
        "hform_pts", "aform_pts", "h2h_pts", "h2h_gd", "h2h_n", "rest_d", "n_h", "sot_d", "shots_d", "corn_d"]
ODDS = ["q_h", "q_d", "q_a"]
EXTRA = ["HS", "AS", "HST", "AST", "HC", "AC"]
MIN_EDGE = 0.05
PROP = ["Regresión logística", "Random Forest", "Gradient Boosting"]
CASA = "Cuotas de la casa (referencia)"


def temporada(d):
    return d.year if d.month >= 7 else d.year - 1


def cuotas(r, cierre=False):
    for p in ("Avg", "B365"):
        o = [r.get(f"{p}{'C' if cierre else ''}{k}", np.nan) for k in "HDA"]
        if all(pd.notna(x) and x > 1 for x in o):
            return o
    return [np.nan] * 3


def boot(v, n=1000):
    v = np.asarray(v, float)
    if len(v) < 5:
        return None
    g = np.random.default_rng(0)
    m = [v[g.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


class Estado:
    def __init__(s):
        s.elo = defaultdict(lambda: 1500.0)
        s.form = defaultdict(lambda: deque(maxlen=5))
        s.hf = defaultdict(lambda: deque(maxlen=5))
        s.af = defaultdict(lambda: deque(maxlen=5))
        s.ext = defaultdict(lambda: deque(maxlen=5))
        s.last, s.temp = {}, None
        s.tabla = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
        s.h2h = defaultdict(list)

    def _elo(s, e, t):
        return 0.75 * s.elo[e] + 0.25 * 1500 if t != s.temp else s.elo[e]

    def feats(s, h, a, f, o):
        t = temporada(f)
        tb = s.tabla[t] if t in s.tabla else {}
        orden = sorted(tb, key=lambda x: (-tb[x][0], -(tb[x][1] - tb[x][2]), -tb[x][1]))
        mid = (len(orden) + 1) / 2
        pos = lambda x: orden.index(x) + 1 if x in tb else mid
        ppg = lambda x: tb[x][0] / tb[x][3] if x in tb and tb[x][3] else 1.3
        gdp = lambda x: (tb[x][1] - tb[x][2]) / tb[x][3] if x in tb and tb[x][3] else 0.0
        fm = lambda dq, i, d0: np.mean([v[i] for v in dq]) if dq else d0
        hh = s.h2h[frozenset((h, a))][-5:]
        hp = [(3 if (g if c == h else k) > (k if c == h else g) else 1 if g == k else 0) for c, g, k in hh]
        hg = [(g - k) if c == h else (k - g) for c, g, k in hh]
        rest = lambda x: min(14, (f - s.last[x]).days) if x in s.last else 7
        eh, ea = s._elo(h, t) + 60, s._elo(a, t)
        d = dict(elo_d=(eh - ea) / 400, elo_h=eh / 400, elo_a=ea / 400,
                 ppg_d=ppg(h) - ppg(a), pos_d=(pos(h) - pos(a)) / 20, gd_d=gdp(h) - gdp(a),
                 form_pts_d=fm(s.form[h], 0, 1.3) - fm(s.form[a], 0, 1.3),
                 form_gf_d=fm(s.form[h], 1, 1.3) - fm(s.form[a], 1, 1.3),
                 form_ga_d=fm(s.form[h], 2, 1.3) - fm(s.form[a], 2, 1.3),
                 hform_pts=fm(s.hf[h], 0, 1.5), aform_pts=fm(s.af[a], 0, 1.1),
                 h2h_pts=np.mean(hp) if hp else 1.3, h2h_gd=np.mean(hg) if hg else 0.0, h2h_n=len(hh),
                 rest_d=rest(h) - rest(a), n_h=(tb[h][3] if h in tb else 0) / 38,
                 sot_d=fm(s.ext[h], 0, 0.0) - fm(s.ext[a], 0, 0.0),
                 shots_d=fm(s.ext[h], 1, 0.0) - fm(s.ext[a], 1, 0.0),
                 corn_d=fm(s.ext[h], 2, 0.0) - fm(s.ext[a], 2, 0.0))
        if all(pd.notna(o)):
            q = 1 / np.array(o)
            q = q / q.sum()
            d.update(q_h=q[0], q_d=q[1], q_a=q[2])
        else:
            d.update(q_h=np.nan, q_d=np.nan, q_a=np.nan)
        return d

    def update(s, h, a, f, hg, ag, ex=None):
        t = temporada(f)
        if t != s.temp:
            for k in list(s.elo):
                s.elo[k] = 0.75 * s.elo[k] + 0.25 * 1500
            s.temp = t
        res = 1 if hg > ag else 0.5 if hg == ag else 0
        e = 1 / (1 + 10 ** ((s.elo[a] - s.elo[h] - 60) / 400))
        k = 20 * (1 + np.log(1 + abs(hg - ag)))
        s.elo[h] += k * (res - e)
        s.elo[a] -= k * (res - e)
        pts = lambda g, c: 3 if g > c else 1 if g == c else 0
        s.form[h].append((pts(hg, ag), hg, ag)); s.form[a].append((pts(ag, hg), ag, hg))
        s.hf[h].append((pts(hg, ag),)); s.af[a].append((pts(ag, hg),))
        if ex and all(pd.notna(v) for v in ex):
            hs, as_, hst, ast, hc, ac = ex
            s.ext[h].append((hst - ast, hs - as_, hc - ac))
            s.ext[a].append((ast - hst, as_ - hs, ac - hc))
        for x, g, c in ((h, hg, ag), (a, ag, hg)):
            r = s.tabla[t][x]
            r[0] += pts(g, c); r[1] += g; r[2] += c; r[3] += 1
            s.last[x] = f
        s.h2h[frozenset((h, a))].append((h, hg, ag))


def preparar(df):
    est, filas = Estado(), []
    for r in df.to_dict("records"):
        o, c = cuotas(r), cuotas(r, True)
        d = est.feats(r["HomeTeam"], r["AwayTeam"], r["Date"], o)
        d.update(y=0 if r["FTHG"] > r["FTAG"] else 1 if r["FTHG"] == r["FTAG"] else 2,
                 o_h=o[0], o_d=o[1], o_a=o[2], c_h=c[0], c_d=c[1], c_a=c[2])
        filas.append(d)
        est.update(r["HomeTeam"], r["AwayTeam"], r["Date"], r["FTHG"], r["FTAG"], [r.get(c, np.nan) for c in EXTRA])
    return pd.DataFrame(filas), est


def modelos():
    imp = lambda m, sc=False: make_pipeline(SimpleImputer(strategy="median"), *([StandardScaler()] if sc else []), m)
    gb = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=1)
    rf = lambda n: RandomForestClassifier(n, min_samples_leaf=15, random_state=1, n_jobs=-1)
    return {
        "Regresión logística": (lambda: imp(LogisticRegression(C=0.5, max_iter=500), True), BASE),
        "Random Forest": (lambda: imp(rf(300)), BASE),
        "Random Forest calibrado": (lambda: imp(CalibratedClassifierCV(rf(200), method="sigmoid", cv=3)), BASE),
        "Gradient Boosting": (gb, BASE),
        "Gradient Boosting + cuotas": (gb, BASE + ODDS),
    }


def metricas(P, y, O, C):
    P = np.clip(P, 1e-6, 1)
    P = P / P.sum(1, keepdims=True)
    n, i = len(y), np.arange(len(y))
    oh = np.eye(3)[y]
    rps = (((np.cumsum(P, 1) - np.cumsum(oh, 1))[:, :2]) ** 2).sum(1).mean() / 2
    m = dict(acierto=float((P.argmax(1) == y).mean()), logloss=float(-np.log(P[i, y]).mean()),
             brier=float(((P - oh) ** 2).sum(1).mean()), rps=float(rps))
    ok = ~np.isnan(O).any(1)
    ev = np.where(ok[:, None], P * O - 1, -9.0)
    k = ev.argmax(1)
    ap = ev.max(1) > MIN_EDGE
    gan = np.where(k == y, O[i, k] - 1, -1.0)
    m["apuestas"] = int(ap.sum())
    m["roi"] = float(gan[ap].mean()) if ap.any() else None
    m["roi_ic"] = boot(gan[ap]) if ap.any() else None
    okc = ap & ~np.isnan(C[i, k])
    m["clv"] = float((O[i, k][okc] / C[i, k][okc] - 1).mean()) if okc.any() else None
    return {a: (round(b, 4) if isinstance(b, float) else b) for a, b in m.items()}


def backtest(X, n_test, bloques=5):
    n = len(X)
    ini = n - n_test
    y = X["y"].values
    O = X[["o_h", "o_d", "o_a"]].values.astype(float)
    C = X[["c_h", "c_d", "c_a"]].values.astype(float)
    q = X[ODDS].values[ini:].astype(float)
    okq = ~np.isnan(q).any(1)
    mods = modelos()
    S = {k: np.zeros((n_test, 3)) for k in list(mods) + ["Frecuencias", "Elo"]}
    cortes = np.linspace(ini, n, bloques + 1).astype(int)
    for a, b in zip(cortes[:-1], cortes[1:]):  # cada bloque se entrena solo con lo anterior
        tr, te = X.iloc[:a], X.iloc[a:b]
        S["Frecuencias"][a - ini:b - ini] = np.bincount(tr["y"], minlength=3) / len(tr)
        S["Elo"][a - ini:b - ini] = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[["elo_d"]], tr["y"]).predict_proba(te[["elo_d"]])
        for nombre, (fab, cols) in mods.items():
            S[nombre][a - ini:b - ini] = fab().fit(tr[cols], tr["y"]).predict_proba(te[cols])
    conj = np.mean([S[k] for k in PROP], axis=0)
    S["Conjunto (promedio)"] = conj
    S["Conjunto + mercado"] = np.where(okq[:, None], 0.5 * conj + 0.5 * np.nan_to_num(q), conj)
    S[CASA] = np.where(okq[:, None], np.nan_to_num(q, nan=1 / 3), 1 / 3)
    corte = int(n_test * 2 / 3)  # primer tramo: elegir; último tramo: calificar sin haber elegido con él
    yt, Ot, Ct = y[ini:], O[ini:], C[ini:]
    ll = lambda P, sl: -np.log(np.clip(P[sl][np.arange(len(yt[sl])), yt[sl]], 1e-6, 1))
    propios = [k for k in S if k not in ("Frecuencias", "Elo", CASA)]
    mejor = min(propios, key=lambda k: ll(S[k], slice(0, corte)).mean())
    fin = slice(corte, n_test)
    tabla = [dict(modelo=k, **metricas(P[fin], yt[fin], Ot[fin], Ct[fin])) for k, P in S.items()]
    dif = boot(ll(S[mejor], fin) - ll(S[CASA], fin)) if okq[fin].any() else None
    veredicto = None if dif is None else ("mejor que la casa" if dif[1] < 0 else "peor que la casa" if dif[0] > 0 else "sin diferencia clara con la casa")
    return tabla, mejor, dict(ic=dif, veredicto=veredicto), corte


def elegir(nombre, P, d):
    conj = np.mean([P[k] for k in PROP], axis=0)
    q = np.array([d["q_h"], d["q_d"], d["q_a"]])
    if nombre == "Conjunto (promedio)":
        return conj
    if nombre == "Conjunto + mercado":
        return conj if np.isnan(q).any() else 0.5 * conj + 0.5 * q
    if "cuotas" in nombre and np.isnan(q).any():
        return conj
    return P[nombre]


def liga(codigo, fixtures):
    df = pd.read_csv(RAW / f"{codigo}.csv", parse_dates=["Date"]).sort_values("Date")
    X, est = preparar(df)
    n_test = max(300, int(len(X) * 0.25))
    tabla, mejor, dif, corte = backtest(X, n_test)
    mods = modelos()
    ent = {k: v[0]().fit(X[v[1]], X["y"]) for k, v in mods.items()}
    preds = []
    fx = fixtures[fixtures["Div"] == codigo] if fixtures is not None else pd.DataFrame()
    for r in fx.to_dict("records"):
        o = cuotas(r)
        d = est.feats(r["HomeTeam"], r["AwayTeam"], r["Date"], o)
        row = pd.DataFrame([d])
        P = {k: ent[k].predict_proba(row[mods[k][1]])[0] for k in mods}
        p = elegir(mejor, P, d)
        preds.append(dict(fecha=r["Date"].strftime("%d/%m"), fecha_iso=r["Date"].strftime("%Y-%m-%d"),
                          local=r["HomeTeam"], visitante=r["AwayTeam"], p=[round(float(x), 4) for x in p],
                          cuotas=[None if pd.isna(x) else float(x) for x in o],
                          edges=[float(p[i] * o[i] - 1) if pd.notna(o[i]) else None for i in range(3)]))
    return dict(nombre=NOMBRES.get(codigo, codigo), n_prueba=n_test, n_eleccion=corte, n_final=n_test - corte,
                n_entrenamiento=len(X), mejor=mejor, dif_casa=dif, tabla=tabla, partidos=preds)


# ---------- historial: guardar antes del partido y calificar después ----------
COLS = ["liga", "fecha", "local", "visitante", "p_h", "p_d", "p_a", "o_h", "o_d", "o_a", "modelo", "generada", "resultado"]


def registrar(res):
    h = pd.read_csv(HIST, dtype=str, keep_default_na=False) if HIST.exists() else pd.DataFrame(columns=COLS)
    filas = h.to_dict("records")
    idx = {(r["liga"], r["fecha"], r["local"], r["visitante"]): i for i, r in enumerate(filas)}
    hoy = date.today().isoformat()
    for cod, L in res.items():
        for m in L["partidos"]:
            if m["fecha_iso"] <= hoy:  # ya empezó: la predicción queda congelada
                continue
            k = (cod, m["fecha_iso"], m["local"], m["visitante"])
            nuevo = dict(liga=cod, fecha=m["fecha_iso"], local=m["local"], visitante=m["visitante"],
                         p_h=m["p"][0], p_d=m["p"][1], p_a=m["p"][2],
                         o_h=m["cuotas"][0] or "", o_d=m["cuotas"][1] or "", o_a=m["cuotas"][2] or "",
                         modelo=L["mejor"], generada=hoy, resultado="")
            if k in idx:
                filas[idx[k]].update(nuevo)
            else:
                filas.append(nuevo)
    pd.DataFrame(filas, columns=COLS).to_csv(HIST, index=False)


def calificar():
    if not HIST.exists():
        return
    h = pd.read_csv(HIST, dtype=str, keep_default_na=False)
    hoy = date.today().isoformat()
    jugados = {}
    for f in RAW.glob("*.csv"):
        if f.stem != "fixtures":
            d = pd.read_csv(f, parse_dates=["Date"])
            for r in d.itertuples():
                jugados[(f.stem, r.Date.strftime("%Y-%m-%d"), r.HomeTeam, r.AwayTeam)] = "H" if r.FTHG > r.FTAG else "D" if r.FTHG == r.FTAG else "A"
    for i, r in h.iterrows():
        if r["resultado"] == "" and r["fecha"] <= hoy:
            h.at[i, "resultado"] = jugados.get((r["liga"], r["fecha"], r["local"], r["visitante"]), "")
    h.to_csv(HIST, index=False)


def seguimiento():
    if not HIST.exists():
        return dict(n=0, pendientes=0)
    h = pd.read_csv(HIST, dtype=str, keep_default_na=False)
    c = h[h["resultado"] != ""]
    out = dict(n=len(c), pendientes=int((h["resultado"] == "").sum()))
    if len(c):
        P = c[["p_h", "p_d", "p_a"]].astype(float).values
        y = c["resultado"].map({"H": 0, "D": 1, "A": 2}).values
        O = c[["o_h", "o_d", "o_a"]].replace("", np.nan).astype(float).values
        m = metricas(P, y, O, np.full_like(O, np.nan))
        out.update(acierto=m["acierto"], logloss=m["logloss"], apuestas=m["apuestas"], roi=m["roi"])
        ok = ~np.isnan(O).any(1)
        if ok.any():
            q = (1 / O[ok]) / (1 / O[ok]).sum(1, keepdims=True)
            out["logloss_casa"] = round(float(-np.log(q[np.arange(ok.sum()), y[ok]]).mean()), 4)
    return out


def main():
    fx = pd.read_csv(RAW / "fixtures.csv", parse_dates=["Date"]) if (RAW / "fixtures.csv").exists() else None
    res = {}
    for f in sorted(RAW.glob("*.csv")):
        if f.stem == "fixtures":
            continue
        print("Entrenando", f.stem)
        res[f.stem] = liga(f.stem, fx)
        print("  mejor:", res[f.stem]["mejor"], "|", res[f.stem]["dif_casa"]["veredicto"])
    calificar()
    registrar(res)
    (DATA / "modelos.json").write_text(json.dumps(
        dict(actualizado=date.today().isoformat(), ligas=res, seguimiento=seguimiento()), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
