# Cuota justa

Cada día, GitHub Actions: descarga resultados, tiros, córners, cuotas y próximos partidos (football-data.co.uk);
calcula variables (Elo, forma, tabla, historial entre rivales, descanso, tiros, córners, cuotas);
entrena varios modelos; los prueba con partidos recientes sin que vean el resultado (walk-forward);
elige el mejor con un tramo y lo califica en otro tramo que no usó para elegir (con intervalos de confianza);
guarda cada predicción antes del partido y la califica cuando termina (`data/historial_predicciones.csv`);
y publica todo en GitHub Pages, con un armador de combinadas (manual o automático: eliges cuántos partidos y el modelo busca en todas las ligas los más probables y con valor).

Activar: Settings → Pages → Source: **GitHub Actions**; luego Actions → "Actualizar datos, entrenar y publicar" → Run workflow.

Opcional (alineaciones y lesionados): clave gratis de api-football.com en Settings → Secrets and variables → Actions → `API_FOOTBALL_KEY`.

Solo para análisis. Las cuotas ya incluyen un margen y mucha información; no hay ganancia asegurada. Mayores de 18 años.
