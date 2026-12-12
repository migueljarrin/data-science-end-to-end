# Criterio de retirada del modelo

El modelo en producción es la versión 1 de `ecu911-alta-demanda` (bosque aleatorio, `min_samples_leaf=100`): cada noche estima, para los 224 cantones, la probabilidad de alta demanda de emergencias en *t+3*, y alerta desde 0.66 (ver [`despliegue.md`](despliegue.md)). Este documento dice cuándo se revisa, cuándo se ajusta y cuándo se apaga, con métricas que el monitoreo ya registra (ver [`monitoreo.md`](monitoreo.md)). Los números de referencia son los del periodo de prueba, julio de 2025 a agosto de 2026.

## Qué reemplaza al modelo si se apaga

La línea base del proyecto: la regla **"t+3 igual que t−4"**, que alerta si el último día que cayó el mismo día de la semana superó el P90 del cantón. No necesita modelo, se calcula con los mismos datos y quien planifica la entiende sin explicación.

| en el periodo de prueba | modelo | regla t−4 | sin alertas |
|---|---|---|---|
| costo por 1000 cantón-días (día sin aviso = 5, falsa alarma = 1) | 348.9 | 360.0 | 393.4 |
| ahorro frente a no alertar | 11.3% | 8.5% | — |
| días de alta demanda avisados (recall) | 16.9% | 23.6% | 0% |
| cantones pequeños: días avisados | 4.2% | 12.1% | 0% |

Mientras se usa la regla, quien planifica pierde poco en costo (de 11.3% a 8.5% de ahorro), pero recibe más alertas que no se cumplen: unas 6 de cada 100 en días normales, frente a 2 con el modelo. Si lo que falla son los datos (los conteos no llegan), la regla también falla: ahí se vuelve al proceso de antes, la planificación de turnos sin alertas.

## Las condiciones

| # | condición | métrica (de dónde sale) | umbral | períodos seguidos | respuesta | riesgo |
|---|---|---|---|---|---|---|
| 1 | el lote de la noche no se completó | peticiones, errores de servidor y cantones desconocidos (`/metricas`) | menos de 224 predicciones, o algún error | 1 noche | **revisar** | operativo |
| 2 | dejaron de llegar datos | PSI de `n_emergencias` (`/deriva`) | > 0.05 | 1 semana | **retirar** hasta que lleguen | operativo |
| 3 | cambió lo que llega | PSI de `nivel_vs_umbral_t3` (`/deriva`) | > 0.15 | 1 semana | **revisar** | operativo |
| 4 | el modelo ahorra menos | ahorro frente a no alertar, promedio de 4 semanas con verdad (`monitoreo/desempeno.py`) | < 5% | 4 semanas | **ajustar** | operativo |
| 5 | el modelo dejó de servir | el mismo ahorro | ≤ 0 | 4 semanas | **retirar**, y usar la regla | operativo |
| 6 | los cantones pequeños casi no reciben aviso | días avisados (recall) del tercio de cantones con menos emergencias, frente al tercio con más (`monitoreo/desempeno.py`, desagregado) | menos de un tercio del recall de los grandes, con al menos 20 días de alta demanda del grupo en la ventana | 2 ventanas de 4 semanas | **ajustar** | ético |

**Por qué esos números:**

1. **Una noche** porque cada noche incompleta deja cantones sin predicción para el turno de *t+3*: hay que repetir el lote antes de las 06:00, y si no se puede, esa noche se planifica con la regla.
2. **Una semana**, porque la ventana del monitor ya reúne 7 noches. Con conteos en 0, cada predicción sale mal y no hay nada que esperar. El umbral de 0.05 es más de cuatro veces el máximo de 59 semanas reales (0.012), y detecta el 10% de los cantones en 0 (ver la sección "Deriva" de `monitoreo.md`).
3. **Una semana y solo revisar**, porque una deriva de datos no siempre daña al modelo: en la simulación, una temporada de alta actividad subió el PSI y el ahorro (19.2% frente a 10.2%). Se revisa si es un error de datos y se mira la condición 4 las semanas siguientes.
4. **Cuatro semanas**, porque el ahorro de una sola semana varía mucho sin que nada cambie: entre 2.7% y 19.9% en las 13 semanas de producción simulada. El promedio de 4 semanas nunca bajó de 5.8%, así que un 5% ya está fuera de lo normal.
5. **Cuatro semanas con ahorro nulo o negativo:** el modelo cuesta lo mismo o más que no tenerlo, y la regla ahorra 8.5% sin modelo.
6. **Dos ventanas de 4 semanas**, porque el recall de 4 semanas de un grupo es ruidoso (el de los cantones pequeños va de 0 a 0.29): una ventana mala sola no alcanza. Con 20 días de alta demanda del grupo se puede juzgar: el mínimo en una ventana real fue 25.

## La condición por grupo: los cantones pequeños

El error del modelo no cae igual en todos los cantones. Si el modelo no avisa, el cantón no refuerza el turno; en un cantón grande sobra personal para absorber un día malo, y en uno pequeño, rural y con pocas unidades, no. Y quienes esperan una ambulancia no saben que existe el modelo: no pueden reclamar.

En el periodo de prueba, con los cantones divididos en tres grupos de 74 o 75 según sus emergencias diarias:

| cantones | emergencias diarias (mediana) | días avisados (recall) | alertas que se cumplen | falsas alarmas cada 100 días normales |
|---|---|---|---|---|
| pequeños | 2.7 | **4.2%** | 31% | 0.6 |
| medianos | 7.7 | 14.8% | 43% | 2.1 |
| grandes | 33.7 | **29.3%** | 36% | 4.5 |

En una ventana típica de 4 semanas, el recall de los cantones pequeños es 0, y el de los grandes, más de 0.2. La causa: en un cantón pequeño el umbral P90 es de unas 5 emergencias, sus conteos son muy variables, y el modelo nunca les da una probabilidad alta (0.43 en promedio en sus días de alta demanda, frente a 0.57 en los grandes). Con un único umbral de 0.66, casi no los alerta. **Esta condición ya se cumple** (ver abajo).

Las regiones Insular y "no delimitada" tienen muy pocos casos (101 y 29 días de alta demanda en 14 meses): no alcanzan el mínimo de una ventana, y se revisan una vez por trimestre.

## Quién decide y quién se entera

| respuesta | quién decide | quién se entera |
|---|---|---|
| **revisar** | el equipo de datos | si afecta la noche, la jefatura de planificación de turnos |
| **ajustar** | el equipo de datos propone una versión nueva; la jefatura de planificación del ECU 911 aprueba que pase a producción | quienes planifican los turnos, con qué cambió |
| **retirar** | la jefatura de planificación, con el equipo de datos | quienes planifican los turnos de los 224 cantones y los operadores (para que no esperen alertas), y la dirección que aprobó el uso del modelo |

**Para volver a producción**, una versión nueva tiene que cumplir el criterio de promoción del registro (más AP en prueba que la versión actual, brecha entre entrenamiento y prueba menor que 0.05; ver `despliegue.md`), mantener al menos un 5% de ahorro en la validación temporal, y avisar a los cantones pequeños al menos un tercio de lo que avisa a los grandes. Con la versión nueva se regenera la referencia de deriva (`python -m monitoreo.simular_deriva`).

## Lo que este criterio no ve

**Que "alta demanda" pierda sentido sin que ninguna métrica cambie.** Todas las condiciones de desempeño miden contra el P90 de cada cantón, fijo con datos hasta junio de 2025, y el volumen de emergencias baja año a año (−11% de 2022 a 2025). Con los años, cada vez menos días superan ese umbral: el modelo puede seguir ahorrando frente a no alertar mientras avisa de días que ya no son "altos" para el personal actual, o deja de avisar de días que sí lo son. La tasa real de alta demanda por semana, que `desempeno.py` ya reporta, es la que puede mostrarlo, pero no tiene umbral. Tampoco ve si quien planifica usa las alertas o las ignora: el ahorro se calcula como si cada alerta se convirtiera en un refuerzo.
