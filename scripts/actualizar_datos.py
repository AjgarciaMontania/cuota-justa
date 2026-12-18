"""Descarga resultados + cuotas y próximos partidos de football-data.co.uk."""
import json, sys
from datetime import date
from pathlib import Path
import pandas as pd

LIGAS = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A",
         "D1": "Bundesliga", "F1": "Ligue 1"}
N_TEMPORADAS = 8
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
BASE = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
CUOTAS = ["AvgH", "AvgD", "AvgA", "B365H", "B365D", "B365A"]
EXTRA = ["HS", "AS", "HST", "AST", "HC", "AC"]
CIERRE = ["AvgCH", "AvgCD", "AvgCA", "B365CH", "B365CD", "B365CA"]
TODAS = BASE + EXTRA + CUOTAS + CIERRE


def temporadas():
    hoy = date.today()
    ini = hoy.year if hoy.month >= 7 else hoy.year - 1
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(ini - N_TEMPORADAS + 1, ini + 1)]


def leer(url, cols):
    d = pd.read_csv(url, encoding="latin-1", on_bad_lines="skip")
    for c in cols:
        if c not in d:
            d[c] = float("nan")
    return d


def descargar(codigo):
    partes = []
    for t in temporadas():
        url = f"https://www.football-data.co.uk/mmz4281/{t}/{codigo}.csv"
        try:
            d = leer(url, TODAS)[TODAS].dropna(subset=BASE)
            d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
            partes.append(d)
            print(f"  {codigo} {t}: {len(d)} partidos")
        except Exception as e:
            print(f"  {codigo} {t}: omitida ({e})")
    return pd.concat(partes).sort_values("Date") if partes else None


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    ok = []
    for codigo, nombre in LIGAS.items():
        print(nombre)
        df = descargar(codigo)
        if df is None or len(df) < 100:
            continue
        df["FTHG"] = df["FTHG"].astype(int)
        df["FTAG"] = df["FTAG"].astype(int)
        df.to_csv(RAW / f"{codigo}.csv", index=False)
        df[["HomeTeam", "AwayTeam", "FTHG", "FTAG"]].to_csv(DATA / f"{codigo}.csv", index=False, header=False)
        ok.append({"codigo": codigo, "nombre": nombre})
    if not ok:
        sys.exit("No se pudo descargar ninguna liga.")
    try:  # próximos partidos
        f = leer("https://www.football-data.co.uk/fixtures.csv", ["Div"] + BASE[:3] + CUOTAS)
        f = f[["Div", "Date", "HomeTeam", "AwayTeam"] + CUOTAS].dropna(subset=["Date", "HomeTeam", "AwayTeam"])
        f["Date"] = pd.to_datetime(f["Date"], dayfirst=True, format="mixed")
        f.to_csv(RAW / "fixtures.csv", index=False)
        print("Próximos partidos:", len(f))
    except Exception as e:
        print("Sin fixtures:", e)
    (DATA / "ligas.json").write_text(json.dumps(
        {"actualizado": date.today().isoformat(), "ligas": ok}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Listo:", [l["codigo"] for l in ok])


if __name__ == "__main__":
    main()
