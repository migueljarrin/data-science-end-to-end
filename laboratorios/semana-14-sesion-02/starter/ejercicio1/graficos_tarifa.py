"""Ejercicio 1: los resultados de noviembre, para dos audiencias.

tarifas_noviembre.csv tiene los 1156 viajes de noviembre del monitoreo de
la Semana 13: la tarifa que estimo la version 1 del modelo, la que se
cobro, y si el viaje tenia tarifa fija. Este script calcula el resumen por
semana y dibuja dos graficos con los mismos datos: uno para el equipo de
datos (grafico_tecnico.png) y otro para la gerencia (grafico_ejecutivo.png).

    python graficos_tarifa.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

MAE_PRUEBA = 1.17

viajes = pd.read_csv("tarifas_noviembre.csv")
viajes["semana"] = pd.to_datetime(viajes["fecha_hora_inicio"]).dt.to_period("W").dt.start_time.dt.strftime("%d/%m")
viajes["error"] = (viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]).abs()
viajes["diferencia"] = viajes["tarifa_cobrada"] - viajes["tarifa_estimada"]

# TODO 1: el resumen por semana: "viajes" (cuantos), "mae" (promedio de
# error), "pagan_20_mas" (fraccion de viajes en que la tarifa cobrada
# supera en mas de 20% a la estimada) y "diferencia" (promedio de
# diferencia, en dolares). Redondea a 3 decimales.
viajes["paga_20_mas"] = viajes["tarifa_cobrada"] > 1.2 * viajes["tarifa_estimada"]
resumen = viajes.groupby("semana").agg(
    viajes=("error", "size"),
    mae=("error", "mean"),
    pagan_20_mas=("paga_20_mas", "mean"),
    diferencia=("diferencia", "mean"),
).round(3)
print(resumen.to_string())

# El grafico tecnico: el MAE por semana, separado por tipo de tarifa, con
# el MAE de prueba como referencia.
por_tipo = viajes.groupby(["semana", "es_tarifa_fija"])["error"].mean().unstack()
por_tipo.columns = ["Taximetro", "Tarifa fija"]
figura, eje = plt.subplots(figsize=(7, 4))
# TODO 2: barras agrupadas con por_tipo.plot(kind="bar", ax=eje), una linea
# horizontal en MAE_PRUEBA (eje.axhline, punteada, con label), la
# leyenda, y titulo y ejes que digan que se mide y en que unidad.
por_tipo.plot(kind="bar", ax=eje, color=["#4C72B0", "#A0A0A0"], rot=0)
eje.axhline(MAE_PRUEBA, linestyle="--", color="black", label=f"MAE en prueba ({MAE_PRUEBA})")
eje.legend(title="Tipo de tarifa")
eje.set_title("MAE por semana y tipo de tarifa, version 1 (noviembre de 2026)")
eje.set_xlabel("Semana (lunes)")
eje.set_ylabel("MAE (USD por viaje)")
figura.tight_layout()
figura.savefig("grafico_tecnico.png", dpi=150)

# El grafico ejecutivo: una sola serie, con el mensaje en el titulo.
figura, eje = plt.subplots(figsize=(7, 4))
# TODO 3: una barra por semana con el porcentaje de pasajeros que pagaron mas
# de 20% sobre lo estimado (resumen["pagan_20_mas"] * 100), las dos
# ultimas semanas de otro color, el valor encima de cada barra, y un
# titulo que diga la conclusion, no la metrica.
porcentaje = resumen["pagan_20_mas"] * 100
colores = ["#A0A0A0"] * (len(porcentaje) - 2) + ["#C44E52"] * 2
barras = eje.bar(porcentaje.index, porcentaje, color=colores)
for barra, valor in zip(barras, porcentaje):
    eje.text(barra.get_x() + barra.get_width() / 2, valor + 1, f"{valor:.0f}%", ha="center", fontsize=12)
# El valor ya esta sobre cada barra: el eje vertical sobra.
eje.set_title(f"Desde el 16 de noviembre, {porcentaje.iloc[-2:].mean():.0f} de cada 100 pasajeros pagan\n"
              "mas de 20% sobre la tarifa que les anunciamos", fontsize=13, loc="left")
eje.set_xlabel("Pasajeros que pagaron mas de 20% sobre lo anunciado, semana del")
eje.set_ylim(0, max(porcentaje) * 1.2)
eje.set_yticks([])
eje.spines[["top", "right", "left"]].set_visible(False)
figura.tight_layout()
figura.savefig("grafico_ejecutivo.png", dpi=150)
print("Graficos guardados: grafico_tecnico.png y grafico_ejecutivo.png")
