"""Pruebas del servicio. Desde la raiz del fork:

    pytest psets/proyecto -v

No usan servicio/modelo.joblib (en GitHub Actions no existe): reemplazan el
modelo por uno que responde 0.25 para cualquier canton, y las referencias
por un canton escrito a mano. Revisan el contrato de la API y las features
que calcula el servicio, no la calidad del modelo.
"""

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import construir_preparacion
from servicio import api
from servicio.deriva import MonitorDeDeriva

# Domingo 1 de junio de 2025: t+3 es el miercoles 4, feriado. Las emergencias
# de t-28 a t son 0, 1, ..., 28.
DIA = {
    "cod_canton": "0101",
    "fecha": "2025-06-01",
    "emergencias": list(range(29)),
    "n_seguridad_ciudadana": 12,
    "n_gestion_sanitaria": 8,
    "n_transito_movilidad": 5,
    "feriados": ["2025-06-04"],
}
# El P90 del canton es 10 para todos los dias de la semana de t+3.
api.referencias = {
    "run_id": "corrida-de-prueba",
    "p90": pd.Series(10.0, index=pd.MultiIndex.from_tuples(
        [("0101", dia) for dia in range(1, 8)], names=["cod_canton", "dia_semana_t3"]), name="p90_t3"),
    "regiones": {"0101": "Sierra"},
}
api.version_servida = "7"


def modelo_de_prueba():
    """La preparacion real con un modelo que responde 0.25: un caso de alta
    demanda de cuatro."""
    X = pd.concat([api.preparar(api.CantonDia(**DIA))] * 4)
    return Pipeline([("preparar", construir_preparacion()), ("modelo", DummyClassifier(strategy="prior"))]).fit(X, [1, 0, 0, 0])


api.modelo = modelo_de_prueba()
cliente = TestClient(api.app)


@pytest.fixture(autouse=True)
def registro_temporal(tmp_path):
    """Cada prueba escribe en su propio registro (tmp_path, una carpeta que
    pytest crea para ella) y empieza con las metricas en cero: las pruebas no
    tocan monitoreo/predicciones.jsonl."""
    api.RUTA_REGISTRO = tmp_path / "predicciones.jsonl"
    api.metricas = api.Metricas()
    api.monitor = MonitorDeDeriva(REFERENCIA_DERIVA)


# Una referencia de deriva escrita a mano, con una ventana de 4 predicciones:
# en el entrenamiento, el 90% de los canton-dias tenia nivel_vs_umbral_t3 bajo
# 1, y la mitad, 10 emergencias o menos.
REFERENCIA_DERIVA = {
    "ventana": 4,
    "features": {
        "nivel_vs_umbral_t3": {"cortes": [1.0], "proporciones": [0.9, 0.1], "umbral": 0.15},
        "n_emergencias": {"cortes": [10.0], "proporciones": [0.5, 0.5], "umbral": 0.05},
    },
}


def test_salud():
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7"}


def test_prediccion_valida():
    respuesta = cliente.post("/predecir", json=DIA)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    # El id cambia en cada prediccion: se comprueba que exista, y el resto exacto.
    assert len(cuerpo.pop("id_prediccion")) == 32
    # 0.25 no alcanza el umbral de 0.66: no hay alerta.
    assert cuerpo == {
        "cod_canton": "0101",
        "fecha_objetivo": "2025-06-04",
        "probabilidad_alta_demanda": 0.25,
        "alerta": False,
        "version_modelo": "7",
    }


def test_cada_prediccion_dice_que_version_la_calculo():
    # Quien reciba una alerta tiene que poder saber que version del modelo la
    # calculo, aunque el servicio se haya actualizado despues.
    respuesta = cliente.post("/predecir", json=DIA)
    assert respuesta.json()["version_modelo"] == "7"


def test_historia_incompleta_se_rechaza():
    dia = {**DIA, "emergencias": list(range(28))}
    respuesta = cliente.post("/predecir", json=dia)
    # 28 dias no alcanzan para lag_28d: FastAPI la rechaza antes de llegar al modelo.
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"][0]["loc"] == ["body", "emergencias"]


def test_canton_desconocido_se_rechaza():
    respuesta = cliente.post("/predecir", json={**DIA, "cod_canton": "9999"})
    assert respuesta.status_code == 404


def test_features_del_servicio_calculadas_a_mano():
    fila = api.preparar(api.CantonDia(**DIA)).iloc[0]
    # t-4, t-11, t-18 y t-25 son 24, 17, 10 y 3: (24 + 17 + 10 + 3) / 4 = 13.5,
    # y 13.5 / 10 = 1.35.
    assert fila["lag_4d"] == 24
    assert fila["nivel_vs_umbral_t3"] == 1.35
    # t-1 es 27; la media de los 7 dias anteriores a t (21 a 27) es 24.
    assert fila["lag_1d"] == 27
    assert fila["media_prev_7d"] == 24
    assert fila["momento_feriado_t3"] == "feriado"
    assert fila["dia_semana_t3"] == 3
    assert fila["es_fin_de_semana"] == 1


def test_cada_prediccion_queda_registrada():
    respuesta = cliente.post("/predecir", json=DIA).json()
    with open(api.RUTA_REGISTRO) as archivo:
        lineas = [json.loads(linea) for linea in archivo]
    assert len(lineas) == 1
    registro = lineas[0]
    assert registro["id_prediccion"] == respuesta["id_prediccion"]
    assert registro["version_modelo"] == "7"
    assert registro["probabilidad_alta_demanda"] == 0.25
    # Lo que hace falta para unirla con la verdad: el canton, el dia objetivo
    # y el umbral P90 de ese dia de la semana.
    assert registro["cod_canton"] == "0101"
    assert registro["fecha_objetivo"] == "2025-06-04"
    assert registro["umbral_p90"] == 10.0
    assert registro["entrada"]["emergencias"] == DIA["emergencias"]


def test_metricas_separan_errores_de_validacion_y_de_servidor(monkeypatch):
    cliente.post("/predecir", json=DIA)
    cliente.post("/predecir", json={**DIA, "emergencias": [1, 2, 3]})
    cliente.post("/predecir", json={**DIA, "cod_canton": "9999"})

    class ModeloRoto:
        def predict_proba(self, X):
            raise RuntimeError("el modelo fallo")

    # Con raise_server_exceptions=False, TestClient devuelve el 500 como lo
    # veria quien llama, en vez de lanzar el error en la prueba.
    monkeypatch.setattr(api, "modelo", ModeloRoto())
    assert TestClient(api.app, raise_server_exceptions=False).post("/predecir", json=DIA).status_code == 500

    resumen = cliente.get("/metricas").json()
    assert resumen["peticiones"] == 4
    assert resumen["errores_validacion"] == 1
    assert resumen["cantones_desconocidos"] == 1
    assert resumen["errores_servidor"] == 1
    assert resumen["latencia_p95_ms"] > 0


def test_la_alerta_de_deriva_se_enciende_lejos_de_la_referencia():
    # DIA tiene nivel_vs_umbral_t3 = 1.35 y 28 emergencias: las cuatro
    # predicciones caen en la casilla alta de cada feature, que en la
    # referencia tiene el 10% y el 50%.
    for _ in range(4):
        cliente.post("/predecir", json=DIA)
    estado = cliente.get("/deriva").json()
    assert estado["predicciones_en_ventana"] == 4
    assert estado["psi"]["nivel_vs_umbral_t3"] > 0.15
    assert estado["alerta"] is True
    assert estado["features_fuera"] == ["nivel_vs_umbral_t3", "n_emergencias"]


def test_la_alerta_de_deriva_espera_a_que_la_ventana_se_llene():
    for _ in range(2):
        cliente.post("/predecir", json=DIA)
    estado = cliente.get("/deriva").json()
    assert estado["predicciones_en_ventana"] == 2
    assert estado["alerta"] is False
