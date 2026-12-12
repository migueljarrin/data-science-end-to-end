"""Servicio de prediccion de alta demanda de emergencias del ECU 911.

Al cierre de cada dia, quien llama (el lote nocturno, un tablero) manda lo que
sabe de un canton: las emergencias de los ultimos 29 dias, los conteos por
servicio del dia y los feriados proximos. El servicio calcula las features con
las mismas funciones del entrenamiento (modelado/pipeline_proyecto.py) y
responde la probabilidad de alta demanda en t+3. Desde psets/proyecto, despues
de python -m servicio.exportar_modelo:

    uvicorn servicio.api:app --port 8000

La documentacion interactiva queda en el puerto 8000, ruta /docs.

Ademas mide la latencia y el codigo de cada prediccion (las metricas del
sistema, en /metricas) y guarda cada prediccion en
monitoreo/predicciones.jsonl, para medir despues cuanto acerto el modelo
cuando se conozca el conteo real de t+3 (monitoreo/desempeno.py).
"""

import json
import os
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, NonNegativeInt

from modelado.pipeline_proyecto import (
    CATEGORICAS,
    NUMERICAS,
    YA_LISTAS,
    calcular_features,
    dia_semana_mas,
    rezagos_y_medias,
)
from servicio.deriva import MonitorDeDeriva

CARPETA = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get("RUTA_MODELO", CARPETA / "modelo.joblib"))
RUTA_REFERENCIAS = Path(os.environ.get("RUTA_REFERENCIAS", CARPETA / "referencias.joblib"))
RUTA_VERSION = Path(os.environ.get("RUTA_VERSION", CARPETA / "modelo_version.txt"))
RUTA_REGISTRO = Path(os.environ.get("RUTA_REGISTRO", CARPETA.parent / "monitoreo" / "predicciones.jsonl"))
RUTA_REFERENCIA_DERIVA = CARPETA / "referencia_deriva.json"

# El umbral de la Semana 11, Sesion 2: el que minimiza el costo en la
# validacion temporal (un dia de alta demanda sin detectar cuesta 5, una falsa
# alarma 1).
UMBRAL = 0.66
# lag_28d y media_prev_28d necesitan los 28 dias anteriores a t.
DIAS_HISTORIA = 29

# El modelo, su version en el registro y sus referencias se cargan una sola
# vez, al arrancar. La version viene del archivo que dejo exportar_modelo.py:
# el contenedor no necesita llegar al servidor de MLflow para saberla.
modelo = None
version_servida = None
referencias = None
if RUTA_MODELO.exists() and RUTA_REFERENCIAS.exists() and RUTA_VERSION.exists():
    modelo = joblib.load(RUTA_MODELO)
    # El bosque se entreno con n_jobs=-1 (todos los nucleos). Para una sola
    # fila, repartir sus 100 arboles entre hilos tarda mas que recorrerlos:
    # con un hilo, la prediccion baja de unos 41 ms a 7 ms, y da lo mismo.
    if hasattr(modelo[-1], "n_jobs"):
        modelo[-1].n_jobs = 1
    version_servida = RUTA_VERSION.read_text().strip()
    referencias = joblib.load(RUTA_REFERENCIAS)


class Metricas:
    """Las metricas del sistema, en memoria: una latencia y un codigo por
    cada peticion a /predecir. Se reinician cuando el servicio arranca."""

    def __init__(self):
        self.latencias_ms = []
        self.codigos = []

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        codigos = np.array(self.codigos, dtype=int)
        sin_peticiones = len(self.latencias_ms) == 0
        return {
            "peticiones": len(self.codigos),
            "errores_validacion": int((codigos == 422).sum()),
            # Un canton que el modelo no conoce: la peticion es valida, pero no se puede responder.
            "cantones_desconocidos": int((codigos == 404).sum()),
            "errores_servidor": int((codigos >= 500).sum()),
            "latencia_p50_ms": None if sin_peticiones else round(float(np.percentile(self.latencias_ms, 50)), 2),
            "latencia_p95_ms": None if sin_peticiones else round(float(np.percentile(self.latencias_ms, 95)), 2),
        }


metricas = Metricas()

# El monitor de deriva: el PSI de nivel_vs_umbral_t3 y de n_emergencias en la
# ultima semana del lote, contra el entrenamiento (monitoreo/simular_deriva.py).
monitor = None
if RUTA_REFERENCIA_DERIVA.exists():
    monitor = MonitorDeDeriva(json.loads(RUTA_REFERENCIA_DERIVA.read_text()))
app = FastAPI(title="Alta demanda de emergencias del ECU 911")


@app.middleware("http")
async def medir(request: Request, call_next):
    """Mide la latencia y el codigo de cada peticion a /predecir. Si la ruta
    lanza un error que nadie atrapa, la respuesta (un 500) se arma fuera de
    este middleware: por eso se cuenta aqui antes de dejarlo seguir."""
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    try:
        respuesta = await call_next(request)
    except Exception:
        metricas.registrar((time.perf_counter() - inicio) * 1000, 500)
        raise
    metricas.registrar((time.perf_counter() - inicio) * 1000, respuesta.status_code)
    return respuesta


class CantonDia(BaseModel):
    """Lo que el ECU 911 sabe de un canton al cierre del dia t."""
    cod_canton: str = Field(examples=["0101"])
    fecha: date = Field(description="El dia t, ya cerrado")
    emergencias: list[NonNegativeInt] = Field(
        min_length=DIAS_HISTORIA, max_length=DIAS_HISTORIA,
        description="Emergencias de cada dia, de t-28 a t: la ultima es la del dia t")
    n_seguridad_ciudadana: NonNegativeInt
    n_gestion_sanitaria: NonNegativeInt
    n_transito_movilidad: NonNegativeInt
    feriados: list[date] = Field(default=[], description="Los feriados entre t y t+4, del calendario")


@app.get("/salud")
def salud():
    return {
        "estado": "ok",
        "modelo_cargado": modelo is not None,
        "version_modelo": version_servida,
    }


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.get("/deriva")
def ver_deriva():
    if monitor is None:
        raise HTTPException(status_code=503, detail="No hay referencia de deriva: corre python -m monitoreo.simular_deriva")
    return monitor.estado()


def preparar(dia):
    """Arma la historia del canton, de t-28 a t+4 (los dias futuros solo
    traen el calendario), y devuelve las features del dia t, calculadas con
    las funciones del entrenamiento."""
    fechas = [dia.fecha + timedelta(days=dias) for dias in range(-(DIAS_HISTORIA - 1), 5)]
    feriados = set(dia.feriados)
    historia = pd.DataFrame({
        "cod_canton": dia.cod_canton,
        "fecha": pd.to_datetime(fechas),
        "dia_semana": [fecha.isoweekday() for fecha in fechas],
        "n_emergencias": list(dia.emergencias) + [np.nan] * 4,
        "es_feriado": [fecha in feriados for fecha in fechas],
        "es_feriado_t3": [fecha + timedelta(days=3) in feriados for fecha in fechas],
    })
    historia = calcular_features(rezagos_y_medias(historia), referencias["p90"])

    fila = historia[historia["fecha"] == pd.Timestamp(dia.fecha)].assign(
        n_seguridad_ciudadana=dia.n_seguridad_ciudadana,
        n_gestion_sanitaria=dia.n_gestion_sanitaria,
        n_transito_movilidad=dia.n_transito_movilidad,
        region=referencias["regiones"][dia.cod_canton],
        mes=dia.fecha.month,
        es_fin_de_semana=int(dia.fecha.isoweekday() >= 6),
        es_feriado=int(dia.fecha in feriados),
    )
    return fila[NUMERICAS + CATEGORICAS + YA_LISTAS]


@app.post("/predecir")
def predecir(dia: CantonDia):
    if dia.cod_canton not in referencias["regiones"]:
        raise HTTPException(status_code=404, detail=f"Canton desconocido: {dia.cod_canton}")
    features = preparar(dia)
    probabilidad = float(modelo.predict_proba(features)[0, 1])
    if monitor is not None:
        monitor.registrar(features.iloc[0].to_dict())
    respuesta = {
        "id_prediccion": uuid.uuid4().hex,
        "cod_canton": dia.cod_canton,
        "fecha_objetivo": dia.fecha + timedelta(days=3),
        "probabilidad_alta_demanda": round(probabilidad, 4),
        "alerta": probabilidad >= UMBRAL,
        "version_modelo": version_servida,
    }
    # Para unir la prediccion con la verdad hacen falta el canton, la fecha
    # objetivo y el umbral con que se define "alta demanda": la verdad es si
    # el conteo real de ese dia supera ese umbral.
    umbral_p90 = referencias["p90"].get((dia.cod_canton, dia_semana_mas(dia.fecha.isoweekday(), 3)))
    registro = {
        **respuesta,
        "fecha_objetivo": str(respuesta["fecha_objetivo"]),
        "momento": datetime.now().isoformat(),
        "umbral_p90": None if umbral_p90 is None else float(umbral_p90),
        "umbral_alerta": UMBRAL,
        "entrada": dia.model_dump(mode="json"),
    }
    RUTA_REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_REGISTRO, "a") as archivo:
        archivo.write(json.dumps(registro) + "\n")
    return respuesta
