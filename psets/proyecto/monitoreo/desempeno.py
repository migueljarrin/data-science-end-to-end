"""El desempeno del modelo en produccion: une cada prediccion del registro
(monitoreo/predicciones.jsonl) con la verdad, y calcula por semana y por
version la metrica de la Semana 11 (la precision promedio, AP) y la del
negocio (el costo por cada 1000 canton-dias: un dia de alta demanda sin
detectar cuesta 5, una falsa alarma 1).

La verdad de una prediccion es si el conteo real del dia objetivo (t+3)
supero el umbral P90 guardado en el registro. Ese conteo existe recien cuando
el dia objetivo cierra: una semana solo se evalua cuando ya cerraron todos sus
dias objetivo. Mientras tanto, la tasa de alertas y la probabilidad promedio
se pueden calcular el mismo dia, sin la verdad.

    cd psets/proyecto
    python -m monitoreo.desempeno 2026-09-01

La fecha es "hoy": la verdad que se conoce es la de los dias anteriores a esa
fecha. Sin fecha, usa el dia siguiente al ultimo de la OBT.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from modelado.pipeline_proyecto import RUTA_DATOS

CARPETA = Path(__file__).resolve().parent
RUTA_REGISTRO = CARPETA / "predicciones.jsonl"
COSTO_FALSO_NEGATIVO = 5
COSTO_FALSO_POSITIVO = 1

# Las referencias del periodo de prueba (julio de 2025 a agosto de 2026) con
# que se aprobo la version 1 (Semana 11, Sesion 2).
AP_REFERENCIA = 0.2327
COSTO_REFERENCIA = 348.9
# La tasa de alertas no tiene una referencia fija: cambia mucho con el mes
# (en el periodo de prueba fue 0% en enero y 11% en diciembre) y baja ano a
# ano. Cada semana se compara con el promedio de las 4 anteriores: la alerta
# avisa de un cambio brusco, no de la estacion.
SEMANAS_REFERENCIA = 4


def cargar_registro(ruta=RUTA_REGISTRO):
    registro = pd.read_json(ruta, lines=True, dtype={"cod_canton": str, "version_modelo": str})
    registro["fecha_objetivo"] = pd.to_datetime(registro["fecha_objetivo"])
    registro["semana"] = registro["fecha_objetivo"].dt.to_period("W").dt.start_time.dt.date
    return registro


def con_verdad(registro, obt, hoy):
    """Agrega a cada prediccion el conteo real del dia objetivo y si fue alta
    demanda, solo para los dias objetivo anteriores a hoy (los que ya cerraron).
    Las predicciones que todavia no se habian hecho hoy (las del lote de hoy en
    adelante) se dejan fuera."""
    registro = registro[registro["fecha_objetivo"] - pd.Timedelta(days=3) < hoy]
    conteos = obt[["cod_canton", "fecha", "n_emergencias"]].rename(
        columns={"fecha": "fecha_objetivo", "n_emergencias": "conteo_real"})
    unido = registro.merge(conteos, on=["cod_canton", "fecha_objetivo"], how="left")
    unido.loc[unido["fecha_objetivo"] >= hoy, "conteo_real"] = np.nan
    unido["alta_demanda"] = np.where(unido["conteo_real"].isna(), np.nan,
                                     (unido["conteo_real"] > unido["umbral_p90"]).astype(float))
    return unido


def costo_por_mil(real, alerta):
    falsos_negativos = ((real == 1) & ~alerta).sum()
    falsos_positivos = ((real == 0) & alerta).sum()
    return 1000 * (falsos_negativos * COSTO_FALSO_NEGATIVO + falsos_positivos * COSTO_FALSO_POSITIVO) / len(real)


def por_semana(unido, hoy):
    """Una fila por semana y version. Las metricas sin verdad salen siempre;
    las que necesitan la verdad, solo en las semanas maduras."""
    filas = []
    for (semana, version), grupo in unido.groupby(["semana", "version_modelo"]):
        fila = {
            "semana": semana,
            "version_modelo": version,
            "predicciones": len(grupo),
            "tasa_alertas": round(grupo["alerta"].mean(), 4),
            "probabilidad_media": round(grupo["probabilidad_alta_demanda"].mean(), 4),
        }
        madura = pd.Timestamp(semana) + pd.Timedelta(days=6) < hoy
        if madura:
            real, alerta = grupo["alta_demanda"], grupo["alerta"].astype(bool)
            fila.update({
                "tasa_alta_demanda": round(real.mean(), 4),
                "ap": round(average_precision_score(real, grupo["probabilidad_alta_demanda"]), 4),
                "recall": round(((real == 1) & alerta).sum() / (real == 1).sum(), 4),
                "costo_por_1000": round(costo_por_mil(real, alerta), 1),
                # Sin modelo (nunca alertar), cada dia de alta demanda queda sin
                # detectar: una semana con mas dias de alta demanda cuesta mas
                # aunque el modelo no haya empeorado.
                "costo_sin_modelo": round(costo_por_mil(real, pd.Series(False, index=real.index)), 1),
            })
            fila["ahorro"] = round(1 - fila["costo_por_1000"] / fila["costo_sin_modelo"], 3)
        filas.append(fila)
    tabla = pd.DataFrame(filas).set_index(["semana", "version_modelo"])
    # La referencia de la tasa de alertas: el promedio de las semanas anteriores.
    # Las semanas incompletas (la primera y la ultima) no cuentan.
    completas = tabla["tasa_alertas"].where(tabla["predicciones"] == tabla["predicciones"].max())
    tabla["tasa_alertas_4_previas"] = (completas.groupby(level="version_modelo")
                                       .transform(lambda s: s.shift(1).rolling(SEMANAS_REFERENCIA, min_periods=2).mean())
                                       .round(4))
    return tabla


def alertas(tabla):
    """Un mensaje por cada semana que se sale de lo esperado."""
    mensajes = []
    semana_completa = tabla["predicciones"].max()
    for (semana, version), fila in tabla.iterrows():
        referencia = fila["tasa_alertas_4_previas"]
        # Una semana con pocos dias predichos (la del lote de hoy) depende demasiado
        # de esos dias: un feriado solo dispara la tasa.
        completa = fila["predicciones"] == semana_completa
        if completa and not pd.isna(referencia) and not 0.5 * referencia <= fila["tasa_alertas"] <= 2 * referencia:
            mensajes.append(f"modelo (indirecta): la semana del {semana} (version {version}) alerto en "
                            f"{fila['tasa_alertas']:.3f} de los canton-dias, frente a {referencia:.3f} en las semanas anteriores")
        if "ap" in fila and not pd.isna(fila["ap"]) and fila["ap"] < 0.75 * AP_REFERENCIA:
            mensajes.append(f"modelo: la semana del {semana} (version {version}) tuvo AP {fila['ap']:.3f}")
        # El costo solo no sirve de alerta: sube cuando la semana tiene mas dias de
        # alta demanda, aunque el modelo no haya empeorado. Lo que importa es si
        # el modelo sigue ahorrando frente a no alertar nunca.
        if "ahorro" in fila and not pd.isna(fila["ahorro"]) and fila["ahorro"] <= 0:
            mensajes.append(f"modelo: la semana del {semana} (version {version}) costo {fila['costo_por_1000']:.1f} "
                            f"por 1000 canton-dias, sin ahorro frente a no alertar ({fila['costo_sin_modelo']:.1f})")
    return mensajes


if __name__ == "__main__":
    obt = pd.read_csv(RUTA_DATOS, dtype={"cod_canton": str}, parse_dates=["fecha"])
    hoy = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else obt["fecha"].max() + pd.Timedelta(days=1)
    unido = con_verdad(cargar_registro(), obt, hoy)
    tabla = por_semana(unido, hoy)
    tabla.to_csv(CARPETA / "desempeno_por_semana.csv")

    print(f"{len(unido)} predicciones registradas, con verdad hasta el {(hoy - pd.Timedelta(days=1)).date()}")
    print(tabla.to_string())
    maduras = unido[unido["alta_demanda"].notna()]
    if len(maduras):
        print(f"\nTotal con verdad ({len(maduras)} canton-dias): AP "
              f"{average_precision_score(maduras['alta_demanda'], maduras['probabilidad_alta_demanda']):.4f}, "
              f"costo {costo_por_mil(maduras['alta_demanda'], maduras['alerta'].astype(bool)):.1f} por 1000 "
              f"(referencias: AP {AP_REFERENCIA}, costo {COSTO_REFERENCIA})")
    print("\nAlertas:")
    for mensaje in alertas(tabla) or ["ninguna"]:
        print("-", mensaje)
