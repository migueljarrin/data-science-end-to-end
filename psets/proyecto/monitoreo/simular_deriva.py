"""Simula deriva de datos y deriva conceptual sobre el periodo de prueba
(julio de 2025 a agosto de 2026), con el modelo del servicio, y elige el
umbral de la alerta de deriva. Guarda la referencia que usa el servicio en
servicio/referencia_deriva.json y la tabla en monitoreo/deriva_simulacion.csv.

    cd psets/proyecto
    python -m monitoreo.simular_deriva

Una ventana es una semana del lote nocturno: 7 noches x 224 cantones = 1568
canton-dias. Se vigilan dos features:

- nivel_vs_umbral_t3, la que mas usa el modelo: el nivel reciente de cada
  canton frente a su propio umbral, sin importar el tamano del canton.
- n_emergencias, el conteo del dia: detecta datos que dejan de llegar (un
  canton que reporta 0), que nivel_vs_umbral_t3 ve recien dias despues.

momento_feriado_t3 no sirve para esto: una semana con un feriado se aleja
mucho de la referencia (PSI de hasta 2), y es el calendario, no una deriva.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from modelado.pipeline_proyecto import CATEGORICAS, NUMERICAS, YA_LISTAS, cargar_y_dividir

CARPETA = Path(__file__).resolve().parent
RAIZ = CARPETA.parent
VENTANA = 7 * 224
FEATURES = ["nivel_vs_umbral_t3", "n_emergencias"]
UMBRAL_ALERTA = 0.66            # el umbral de decision del servicio
UMBRALES_PSI = [0.03, 0.05, 0.10, 0.15, 0.20]
MINIMO = 0.0001


def psi(referencia, actual):
    referencia = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    actual = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


def proporciones(valores, cortes):
    conteo, _ = np.histogram(pd.Series(valores).dropna(), bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / conteo.sum()


X_ent, X_prueba, y_ent, y_prueba = cargar_y_dividir(columnas_extra=["fecha", "obj_n_emergencias_t3", "p90_t3"])
modelo = joblib.load(RAIZ / "servicio" / "modelo.joblib")
modelo[-1].n_jobs = -1  # aqui se predicen miles de filas a la vez

# La referencia: los deciles de cada feature en el entrenamiento.
referencia = {}
for feature in FEATURES:
    cortes = np.quantile(X_ent[feature].dropna(), np.linspace(0.1, 0.9, 9))
    referencia[feature] = {"cortes": [float(c) for c in cortes],
                           "proporciones": [float(p) for p in proporciones(X_ent[feature], cortes)]}

prueba = X_prueba.assign(y_3=y_prueba.to_numpy(), probabilidad=modelo.predict_proba(X_prueba[NUMERICAS + CATEGORICAS + YA_LISTAS])[:, 1])


def medir(ventana, nombre):
    """El PSI de las dos features y el desempeno del modelo en una ventana.
    Si la ventana cambio las features, el modelo vuelve a predecir."""
    if "repredecir" in ventana.attrs:
        ventana = ventana.assign(probabilidad=modelo.predict_proba(ventana[NUMERICAS + CATEGORICAS + YA_LISTAS])[:, 1])
    alerta = ventana["probabilidad"] >= UMBRAL_ALERTA
    real = ventana["y_3"]
    fila = {"escenario": nombre}
    for feature in FEATURES:
        fila[f"psi_{feature}"] = psi(referencia[feature]["proporciones"], proporciones(ventana[feature], referencia[feature]["cortes"]))
    fila["tasa_alta_demanda"] = real.mean()
    fila["ap"] = average_precision_score(real, ventana["probabilidad"])
    fila["recall"] = ((real == 1) & alerta).sum() / max((real == 1).sum(), 1)
    costo = 5 * ((real == 1) & ~alerta).sum() + ((real == 0) & alerta).sum()
    fila["ahorro"] = 1 - costo / (5 * (real == 1).sum())
    return fila


def ventana_al_azar(semilla, pesos=None):
    return prueba.sample(VENTANA, replace=True, weights=pesos, random_state=semilla)


def alta_actividad(semilla, peso):
    """Deriva de datos: una temporada (lluvias, fiestas) en que muchos cantones
    ya vienen cerca de su umbral. Los canton-dias con nivel_vs_umbral_t3 > 1
    tienen `peso` veces mas probabilidad de salir."""
    return ventana_al_azar(semilla, np.where(prueba["nivel_vs_umbral_t3"] > 1, peso, 1))


def datos_que_no_llegan(semilla, fraccion):
    """Deriva de datos: el envio diario de `fraccion` de los cantones falla y
    su conteo del dia llega en 0. Lo que paso de verdad (y_3) no cambia."""
    ventana = ventana_al_azar(semilla).copy()
    fallan = np.random.default_rng(semilla).random(len(ventana)) < fraccion
    ventana.loc[fallan, ["n_emergencias", "n_seguridad_ciudadana", "n_gestion_sanitaria", "n_transito_movilidad"]] = 0
    ventana.attrs["repredecir"] = True
    return ventana


def mas_registros(semilla, aumento):
    """Deriva conceptual: el ECU 911 abre un canal nuevo (una app, WhatsApp) y
    desde t+3 registra `aumento` veces mas emergencias. Lo que el modelo ve
    (los dias anteriores) no cambia; cambia cuantos dias superan el umbral."""
    ventana = ventana_al_azar(semilla).copy()
    ventana["y_3"] = (ventana["obj_n_emergencias_t3"] * aumento > ventana["p90_t3"]).astype(int)
    return ventana


semanas = [medir(semana, "semana real") for _, semana in prueba.groupby(prueba["fecha"].dt.to_period("W")) if len(semana) == VENTANA]
normales = pd.DataFrame(semanas)

filas = [{**normales.drop(columns="escenario").median(), "escenario": f"semanas reales (mediana de {len(normales)})"},
         {**normales.drop(columns="escenario").max(), "escenario": "semanas reales (maximo; el desempeno, el peor)"}]
filas[-1].update({"ap": normales["ap"].min(), "recall": normales["recall"].min(), "ahorro": normales["ahorro"].min()})
escenarios = [
    ("ventana al azar, sin cambios", ventana_al_azar),
    ("datos: alta actividad x2", lambda s: alta_actividad(s, 2)),
    ("datos: alta actividad x4", lambda s: alta_actividad(s, 4)),
    ("datos: 10% de cantones en 0", lambda s: datos_que_no_llegan(s, 0.10)),
    ("datos: 30% de cantones en 0", lambda s: datos_que_no_llegan(s, 0.30)),
    ("conceptual: +10% de registros", lambda s: mas_registros(s, 1.10)),
    ("conceptual: +20% de registros", lambda s: mas_registros(s, 1.20)),
]
simuladas = {}
for nombre, generar in escenarios:
    medidas = pd.DataFrame([medir(generar(semilla), nombre) for semilla in range(20)])
    simuladas[nombre] = medidas
    filas.append({**medidas.drop(columns="escenario").mean(), "escenario": nombre})

tabla = pd.DataFrame(filas)[["escenario"] + [f"psi_{f}" for f in FEATURES] + ["tasa_alta_demanda", "ap", "recall", "ahorro"]].round(4)
tabla.to_csv(CARPETA / "deriva_simulacion.csv", index=False)
print(tabla.to_string(index=False))


# Un umbral por feature: n_emergencias se mueve diez veces menos que
# nivel_vs_umbral_t3 en una semana real, y un mismo umbral para las dos
# dejaria a n_emergencias sin ver nada.
umbrales = pd.DataFrame([{
    "feature": feature,
    "umbral": umbral,
    "falsas_alarmas_semanas_reales": (normales[f"psi_{feature}"] > umbral).mean(),
    **{f"deteccion: {nombre}": (simuladas[nombre][f"psi_{feature}"] > umbral).mean()
       for nombre in ["datos: alta actividad x4", "datos: 10% de cantones en 0", "conceptual: +20% de registros"]},
} for feature in FEATURES for umbral in UMBRALES_PSI])
print()
print(umbrales.to_string(index=False))

# nivel_vs_umbral_t3: el menor umbral sin falsas alarmas en 59 semanas reales
# (su maximo fue 0.12). n_emergencias: su maximo real fue 0.012, y con 0.05
# ve el 10% de cantones en 0 sin ninguna falsa alarma.
UMBRALES_ELEGIDOS = {"nivel_vs_umbral_t3": 0.15, "n_emergencias": 0.05}
for feature, umbral in UMBRALES_ELEGIDOS.items():
    referencia[feature]["umbral"] = umbral
with open(RAIZ / "servicio" / "referencia_deriva.json", "w") as archivo:
    json.dump({"ventana": VENTANA, "features": referencia}, archivo, indent=2)
print(f"\nReferencia guardada en servicio/referencia_deriva.json: umbrales {UMBRALES_ELEGIDOS}, ventana de {VENTANA}")
