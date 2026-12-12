"""Arma las dos diapositivas de resultados del proyecto, con los mismos datos:
docs/resultados_tecnico.pdf (para el equipo de datos) y
docs/resultados_ejecutivo.pdf (para quien decide si se usa el modelo).

Los numeros del periodo de prueba salen de predecir con el modelo del
servicio (servicio/modelo.joblib); los del monitoreo, de
monitoreo/desempeno_por_semana.csv. La comparacion de modelos y la validacion
temporal vienen del registro de MLflow de la Semana 11 (experimento
ecu911-alta-demanda-t3) y de su validacion cruzada.

    cd psets/proyecto
    python -m docs.diapositivas_resultados
"""

import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from modelado.pipeline_proyecto import CATEGORICAS, NUMERICAS, YA_LISTAS, cargar_y_dividir

RAIZ = Path(__file__).resolve().parent.parent
UMBRAL = 0.66
COSTO_SIN_DETECTAR, COSTO_FALSA_ALARMA = 5, 1
AZUL, GRIS, ROJO = "#2F5D8A", "#B8B8B8", "#C44E52"

# Semana 11, Sesion 1: AP en el periodo de prueba de cada modelo registrado.
AP_MODELOS = {
    "sin modelo": 0.0787,
    "regla t−4 > P90": 0.1163,
    "logística": 0.2252,
    "bosque v1 (en uso)": 0.2327,
    "red neuronal": 0.2425,
}
# Semana 11, Sesion 2: validacion cruzada temporal, 5 pliegues.
AP_TEMPORAL = {"bosque": (0.1339, 0.0282), "red": (0.1243, 0.0261)}

# El periodo de prueba, con el modelo del servicio.
_, X_prueba, _, y_prueba = cargar_y_dividir(columnas_extra=["fecha"])
modelo = joblib.load(RAIZ / "servicio" / "modelo.joblib")
modelo[-1].n_jobs = -1
probabilidad = modelo.predict_proba(X_prueba[NUMERICAS + CATEGORICAS + YA_LISTAS])[:, 1]
alerta = probabilidad >= UMBRAL
real = y_prueba.to_numpy()
semanas = X_prueba["fecha"].nunique() / 7
anticipados = int((alerta & (real == 1)).sum())
falsas = int((alerta & (real == 0)).sum())
alta_demanda = int(real.sum())
ahorro = 1 - (COSTO_SIN_DETECTAR * (alta_demanda - anticipados) + COSTO_FALSA_ALARMA * falsas) / (COSTO_SIN_DETECTAR * alta_demanda)
ap_prueba = average_precision_score(real, probabilidad)
por_mes = pd.DataFrame({"mes": X_prueba["fecha"].dt.to_period("M"), "real": real, "anticipado": alerta & (real == 1)}).groupby("mes").sum()

monitoreo = pd.read_csv(RAIZ / "monitoreo" / "desempeno_por_semana.csv").dropna(subset=["ap"])
c = {
    "ap": ap_prueba, "recall": anticipados / alta_demanda, "precision": anticipados / (anticipados + falsas),
    "ahorro": ahorro, "por_semana": alta_demanda / semanas, "anticipados_semana": anticipados / semanas,
    "alertas_semana": (anticipados + falsas) / semanas, "ap_semanal_min": monitoreo["ap"].min(),
    "ap_semanal_max": monitoreo["ap"].max(),
    "semanas_monitoreo": len(monitoreo), "ahorro_monitoreo": monitoreo["ahorro"].mean(),
}
print({clave: round(valor, 4) for clave, valor in c.items()})


def diapositiva(titulo, lineas, ruta, dibujar, anchos=(1,)):
    """Una diapositiva 16:9: el titulo arriba, el grafico al medio y hasta
    cuatro lineas abajo."""
    figura = plt.figure(figsize=(13.33, 7.5))
    figura.text(0.04, 0.93, titulo, fontsize=20, weight="bold", va="top", wrap=True)
    rejilla = figura.add_gridspec(1, len(anchos), left=0.13, right=0.97, top=0.76, bottom=0.36, width_ratios=anchos, wspace=0.3)
    dibujar([figura.add_subplot(rejilla[0, i]) for i in range(len(anchos))])
    for i, linea in enumerate(lineas):
        figura.text(0.04, 0.27 - i * 0.065, "•  " + linea, fontsize=12.5, va="top", wrap=True)
    figura.savefig(ruta)
    if os.environ.get("VISTA_PREVIA"):
        figura.savefig(Path(os.environ["VISTA_PREVIA"]) / ruta.with_suffix(".png").name, dpi=80)
    plt.close(figura)
    print("Guardada", ruta.relative_to(RAIZ))


def graficos_tecnicos(ejes):
    comparacion, semanal = ejes
    nombres = list(AP_MODELOS)
    colores = [AZUL if "en uso" in nombre else GRIS for nombre in nombres]
    comparacion.barh(nombres, list(AP_MODELOS.values()), color=colores)
    for posicion, valor in enumerate(AP_MODELOS.values()):
        comparacion.text(valor + 0.004, posicion, f"{valor:.3f}", va="center", fontsize=11)
    comparacion.set_title("AP en el período de prueba (jul-2025 a ago-2026)", fontsize=12, loc="left")
    comparacion.set_xlim(0, 0.29)
    comparacion.spines[["top", "right"]].set_visible(False)

    semana = pd.to_datetime(monitoreo["semana"])
    semanal.plot(semana, monitoreo["ap"], marker="o", color=AZUL, label="AP semanal")
    semanal.axhline(c["ap"], linestyle="--", color="black", label=f"AP en prueba ({c['ap']:.3f})")
    semanal.axhline(AP_MODELOS["regla t−4 > P90"], linestyle=":", color=GRIS, label="regla de línea base (0.116)")
    semanal.set_title("AP por semana en producción simulada (jun a ago-2026)", fontsize=12, loc="left")
    semanal.set_ylim(0, 0.4)
    semanal.legend(fontsize=9, loc="lower left")
    semanal.tick_params(axis="x", labelrotation=30)
    semanal.spines[["top", "right"]].set_visible(False)


def grafico_ejecutivo(ejes):
    (eje,) = ejes
    meses = por_mes.index.strftime("%b %Y")
    eje.bar(meses, por_mes["real"], color=GRIS, label="días de alta demanda sin aviso")
    eje.bar(meses, por_mes["anticipado"], color=AZUL, label="días de alta demanda avisados 3 días antes")
    eje.set_title("Días de emergencias fuera de lo normal en los 224 cantones, por mes", fontsize=12, loc="left")
    eje.legend(fontsize=11, frameon=False)
    eje.tick_params(axis="x", labelrotation=30)
    eje.spines[["top", "right"]].set_visible(False)


diapositiva(
    f"Bosque aleatorio (v1): AP de {c['ap']:.3f} en prueba temporal, el doble de la línea base, "
    f"y entre {c['ap_semanal_min']:.2f} y {c['ap_semanal_max']:.2f} cada semana en {c['semanas_monitoreo']} semanas de producción simulada",
    [
        f"Modelo: bosque de 100 árboles (min_samples_leaf=100), versión 1 de ecu911-alta-demanda. La red neuronal saca 0.010 más de AP en prueba, "
        f"pero pierde en los 5 pliegues de la validación temporal ({AP_TEMPORAL['bosque'][0]} ± {AP_TEMPORAL['bosque'][1]} frente a {AP_TEMPORAL['red'][0]}) y no se puede explicar.",
        "Validación por fecha: entrenamiento jul-2021 a jun-2025, prueba jul-2025 a ago-2026 (94.976 cantón-días, 7.9% de alta demanda). "
        "Una validación al azar sobreestima la AP en un 45% (0.195).",
        f"Umbral 0.66, elegido por costo (día sin detectar = 5, falsa alarma = 1): recall {c['recall']:.3f}, precisión {c['precision']:.3f}, "
        f"ahorro de {c['ahorro']:.1%} frente a no alertar. Monitoreo: latencia p95 de 34 ms, PSI con umbral 0.15 y 0.05, sin alertas de modelo.",
        "Limitaciones: recall bajo; P90 fijo desde jun-2025 con un volumen que baja año a año; la deriva conceptual no mueve el PSI "
        "(y la AP sube con la prevalencia); con el portal mensual, la verdad tarda de 10 a 40 días.",
    ],
    RAIZ / "docs" / "resultados_tecnico.pdf",
    graficos_tecnicos,
    anchos=(1, 1.1),
)

diapositiva(
    f"Con tres días de aviso, el modelo anticipa {c['anticipados_semana']:.0f} días de emergencias fuera de lo normal por semana "
    f"y reduce un {c['ahorro']:.0%} el costo de no estar preparados",
    [
        f"Qué hace: cada noche marca los cantones con riesgo de un día de emergencias fuera de lo normal dentro de tres días. "
        f"Cada semana da unas {c['alertas_semana']:.0f} alertas, y {c['anticipados_semana']:.0f} se cumplen.",
        f"Lo que no hace: no avisa la mayoría de esos días (de cada 6, avisa 1), no detecta picos dentro del mismo día "
        f"y no reemplaza el criterio de quien planifica los turnos.",
        "Recomendamos: usar las alertas como apoyo para reforzar los turnos de los cantones marcados desde el próximo mes, "
        "y revisar cada mes cuántas se cumplieron.",
        "Necesitamos: los conteos diarios del ECU 911 (hoy llegan una vez al mes), y que planificación confirme cuánto cuesta "
        "un día sin refuerzo frente a un refuerzo de más (hoy suponemos 5 a 1).",
    ],
    RAIZ / "docs" / "resultados_ejecutivo.pdf",
    grafico_ejecutivo,
)
