"""Simula el lote nocturno de junio a agosto de 2026: cada noche, despues del
cierre del dia t, una peticion por canton al servicio, con lo que el ECU 911
sabe en ese momento (las emergencias de los 29 dias de t-28 a t, los conteos
por servicio del dia t y los feriados de t a t+4), sacado de la OBT. Al final,
tres peticiones con la historia incompleta, como las que mandaria una version
vieja del lote.

Las peticiones pasan por el servicio completo, middleware incluido, con
TestClient y el modelo exportado (python -m servicio.exportar_modelo). Cada
prediccion queda en monitoreo/predicciones.jsonl, que se borra al empezar.

    cd psets/proyecto
    python -m monitoreo.simular_produccion
"""

import pandas as pd
from fastapi.testclient import TestClient

from modelado.pipeline_proyecto import RUTA_DATOS
from servicio import api

DESDE, HASTA = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-08-28")

if api.RUTA_REGISTRO.exists():
    api.RUTA_REGISTRO.unlink()

obt = pd.read_csv(RUTA_DATOS, dtype={"cod_canton": str}, parse_dates=["fecha"]).sort_values(["cod_canton", "fecha"])
feriados = set(obt.loc[obt["es_feriado"], "fecha"].dt.date)
cantones = {canton: grupo.set_index("fecha") for canton, grupo in obt.groupby("cod_canton")}
cliente = TestClient(api.app)

for t in pd.date_range(DESDE, HASTA):
    for canton, serie in cantones.items():
        cliente.post("/predecir", json={
            "cod_canton": canton,
            "fecha": str(t.date()),
            "emergencias": serie.loc[t - pd.Timedelta(days=28):t, "n_emergencias"].astype(int).tolist(),
            "n_seguridad_ciudadana": int(serie.loc[t, "n_seguridad_ciudadana"]),
            "n_gestion_sanitaria": int(serie.loc[t, "n_gestion_sanitaria"]),
            "n_transito_movilidad": int(serie.loc[t, "n_transito_movilidad"]),
            "feriados": [str(dia) for dia in pd.date_range(t, t + pd.Timedelta(days=4)).date if dia in feriados],
        })

for _ in range(3):
    cliente.post("/predecir", json={"cod_canton": "1701", "fecha": "2026-08-28", "emergencias": [100] * 28,
                                    "n_seguridad_ciudadana": 1, "n_gestion_sanitaria": 1, "n_transito_movilidad": 1})

print(f"Noches simuladas: del {DESDE.date()} al {HASTA.date()}, {len(cantones)} cantones por noche")
print("Metricas del sistema:", cliente.get("/metricas").json())
