"""OPCIONAL: guarda cada día alineaciones y lesionados de los próximos partidos (API-Football).
Necesita el secreto API_FOOTBALL_KEY. El plan gratis da 100 peticiones/día; este script usa ~55.
El endpoint /injuries solo muestra lesiones actuales (no guarda historial), por eso se guardan
fotos diarias para poder usarlas como variables del modelo cuando haya suficientes."""
import json, os, sys, urllib.parse, urllib.request
from datetime import date
from pathlib import Path

KEY = os.environ.get("API_FOOTBALL_KEY")
if not KEY:
    sys.exit("Sin API_FOOTBALL_KEY: se omite la recolección de alineaciones y lesionados.")
LIGAS = {"E0": 39, "SP1": 140, "I1": 135, "D1": 78, "F1": 61}
OUT = Path(__file__).resolve().parent.parent / "data" / "snapshots" / date.today().isoformat()
OUT.mkdir(parents=True, exist_ok=True)
hoy = date.today()
SEASON = hoy.year if hoy.month >= 7 else hoy.year - 1


def get(ep, **p):
    req = urllib.request.Request(f"https://v3.football.api-sports.io/{ep}?{urllib.parse.urlencode(p)}",
                                 headers={"x-apisports-key": KEY})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r).get("response", [])


for cod, lid in LIGAS.items():
    try:
        for f in get("fixtures", league=lid, season=SEASON, next=5):
            fid = f["fixture"]["id"]
            snap = dict(liga=cod, fecha=f["fixture"]["date"], local=f["teams"]["home"]["name"],
                        visitante=f["teams"]["away"]["name"], fixture_id=fid,
                        lesionados=get("injuries", fixture=fid), alineaciones=get("fixtures/lineups", fixture=fid))
            (OUT / f"{fid}.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
        print(cod, "ok")
    except Exception as e:
        print(cod, "falló:", e)
