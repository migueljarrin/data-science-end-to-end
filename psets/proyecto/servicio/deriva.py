"""El monitor de deriva de datos del servicio.

Guarda las features de las ultimas `ventana` predicciones (una semana del
lote: 7 noches x 224 cantones) y compara su distribucion con la del
entrenamiento con el PSI. La referencia, los cortes y el umbral de cada
feature salen de monitoreo/simular_deriva.py, en servicio/referencia_deriva.json.
"""

import numpy as np

MINIMO = 0.0001


def proporciones(valores, cortes):
    """Proporcion de los valores en cada casilla: la primera hasta el primer
    corte y la ultima desde el ultimo, abiertas. Los None y NaN no cuentan."""
    valores = [valor for valor in valores if valor is not None and not np.isnan(valor)]
    if not valores:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(valores, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / conteo.sum()


def psi(referencia, actual):
    referencia = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    actual = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((actual - referencia) * np.log(actual / referencia)))


class MonitorDeDeriva:
    def __init__(self, referencia):
        """`referencia`: {"ventana": n, "features": {nombre: {"cortes": [...],
        "proporciones": [...], "umbral": u}}}."""
        self.ventana = referencia["ventana"]
        self.features = referencia["features"]
        self.valores = {feature: [] for feature in self.features}

    def registrar(self, fila):
        """Agrega las features de una prediccion y deja solo las ultimas `ventana`."""
        for feature, valores in self.valores.items():
            valores.append(fila.get(feature))
            del valores[:-self.ventana]

    def estado(self):
        """Cuantas predicciones hay en la ventana, el PSI de cada feature
        (redondeado a 4 decimales), su umbral, y "alerta": True solo si la
        ventana esta llena y alguna feature pasa su umbral."""
        en_ventana = len(next(iter(self.valores.values())))
        if en_ventana == 0:
            return {"predicciones_en_ventana": 0, "ventana": self.ventana, "psi": {}, "alerta": False}
        valores_psi = {
            feature: round(psi(datos["proporciones"], proporciones(self.valores[feature], datos["cortes"])), 4)
            for feature, datos in self.features.items()
        }
        fuera = [feature for feature, valor in valores_psi.items() if valor > self.features[feature]["umbral"]]
        return {
            "predicciones_en_ventana": en_ventana,
            "ventana": self.ventana,
            "psi": valores_psi,
            "umbrales": {feature: datos["umbral"] for feature, datos in self.features.items()},
            "alerta": en_ventana >= self.ventana and bool(fuera),
            "features_fuera": fuera if en_ventana >= self.ventana else [],
        }
