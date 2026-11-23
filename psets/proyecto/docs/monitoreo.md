# Monitoreo del modelo en producción

El servicio (`servicio/api.py`) responde, cada noche, la probabilidad de alta demanda en *t+3* para los 224 cantones (ver [`despliegue.md`](despliegue.md)). Se vigila en dos niveles:

- **Métricas de sistema:** si el servicio responde, cuánto tarda y con qué errores. Las mide un middleware en cada petición a `/predecir`, y las resume la ruta `/metricas`.
- **Métricas de modelo:** si las predicciones aciertan. Cada predicción queda en `monitoreo/predicciones.jsonl`, con su identificador, el momento, la versión del modelo, la entrada completa, la probabilidad, la alerta, el cantón, la fecha objetivo y el umbral P90 de ese día. `monitoreo/desempeno.py` une ese registro con el conteo real del día objetivo, que sale de la OBT, y calcula las métricas por semana y por versión.

## Cuándo llega la verdad

La verdad de una predicción es si el conteo de emergencias del día *t+3* superó el umbral P90 del cantón. Existe recién **cuando ese día cierra: 3 días después de la predicción**, si el ECU 911 entrega los conteos de cada día. Hoy el proyecto se alimenta del portal público, que publica un archivo por mes alrededor del día 10 del mes siguiente: con esa fuente, la verdad tarda **entre 10 y 40 días**. Una semana se evalúa cuando cerraron todos sus días objetivo.

Mientras tanto, la **tasa de alertas** (la fracción de cantón-días en que el modelo alerta) se conoce el mismo día del lote, sin esperar la verdad. Dice si el modelo cambió de comportamiento, no si acierta.

## Las métricas

| métrica | tipo | de dónde sale | cuándo se conoce | alerta si |
|---|---|---|---|---|
| peticiones por noche | sistema | `/metricas` | al terminar el lote | son menos de 224 (faltan cantones) |
| errores de validación (422) | sistema | `/metricas` | al terminar el lote | hay al menos uno: el lote mandó una historia incompleta o un dato mal formado |
| cantones desconocidos (404) | sistema | `/metricas` | al terminar el lote | hay al menos uno: un cantón que el modelo no conoce (por ejemplo, uno nuevo) |
| errores de servidor (500) | sistema | `/metricas` | al terminar el lote | hay al menos uno |
| latencia p95 | sistema | `/metricas` | al terminar el lote | supera 100 ms (el triple de lo medido) |
| modelo cargado | sistema | `/salud` | en todo momento | `modelo_cargado` es `false` |
| tasa de alertas semanal | modelo (indirecta) | registro | el mismo día del lote | sale del rango de 0.5 a 2 veces el promedio de las 4 semanas anteriores |
| probabilidad media semanal | modelo (indirecta) | registro | el mismo día del lote | sin umbral: acompaña a la tasa de alertas |
| AP semanal | modelo | registro + OBT | cuando cierra el último día objetivo de la semana | es menor que 0.175 (el 75% de la AP en prueba, 0.2327) |
| ahorro frente a no alertar | modelo | registro + OBT | cuando cierra el último día objetivo de la semana | es 0 o negativo: el modelo dejó de ahorrar costo |
| recall y costo por 1000 cantón-días | modelo | registro + OBT | cuando cierra el último día objetivo de la semana | sin umbral: se reportan para explicar el ahorro |

Dos decisiones salieron de mirar los datos, no de la teoría:

- **La tasa de alertas no tiene una referencia fija.** Cambia mucho con el mes (en el periodo de prueba fue 0% en enero de 2026 y 11% en diciembre de 2025) y baja año a año (en agosto: 12.9% en 2021, 1.9% en 2024). Con una referencia fija del 3.5%, el reporte daba 8 falsas alarmas en junio y julio de 2026, cuando la AP y el costo estaban bien. Por eso cada semana se compara con las 4 anteriores: la alerta avisa de un cambio brusco, no de la estación.
- **El costo solo no sirve de alerta.** Una semana con más días de alta demanda cuesta más aunque el modelo no haya empeorado: sin modelo, cada día de alta demanda queda sin detectar. La alerta mira el ahorro frente a no alertar nunca.

## Tres meses de producción simulada

`python -m monitoreo.simular_produccion` simula el lote nocturno de junio a agosto de 2026: 89 noches, 224 cantones por noche, con lo que el ECU 911 sabría al cierre de cada día. Después, `python -m monitoreo.desempeno 2026-09-01` (con la verdad hasta el 31 de agosto) deja la tabla en `monitoreo/desempeno_por_semana.csv`. Los dos se corren desde `psets/proyecto/`.

**Sistema:** 19.939 peticiones, 3 errores de validación (las tres peticiones con la historia incompleta que el script manda a propósito), 0 cantones desconocidos y 0 errores de servidor. La primera corrida dio una latencia p50 de 51 ms y una p95 de 81 ms, alta para una sola fila: el bosque se entrenó con `n_jobs=-1` y repartía sus 100 árboles entre 8 hilos en cada petición. Con un hilo, el servicio predice lo mismo (0 predicciones distintas en una noche completa) y la latencia bajó a p50 de 21 ms y p95 de 34 ms.

**Modelo:** con la verdad de los 19.936 cantón-días, la AP fue 0.2463 (en prueba, 0.2327), y el modelo ahorró entre un 2.7% y un 19.9% del costo frente a no alertar nunca, según la semana (9.4% en promedio). Ninguna semana tuvo AP baja ni ahorro negativo. Las dos alertas indirectas, en las semanas del 3 y del 10 de agosto, marcan un cambio real: la tasa de alertas pasó de 1.5% a 4.4% y 5.2%, y también subieron los días de alta demanda (de 6.6% a 8.2% y 10.3%). El modelo alertó más porque hubo más alta demanda, y en esas semanas ahorró más (12.7% y 15.2%). La alerta indirecta de la semana del 3 aparece el 7 de agosto, apenas el lote completa las predicciones de esa semana. La verdad de esa semana está completa el 10 de agosto si los conteos llegan cada día (3 días después), o hacia el 10 de septiembre con el portal público (más de un mes después).

## Lo que este monitoreo no ve

- **Un cambio en la relación entre las features y la alta demanda** que no mueva la tasa de alertas: el modelo seguiría alertando lo mismo, en los días equivocados. Solo la AP y el ahorro lo muestran, cuando llega la verdad.
- **Umbrales P90 desactualizados.** El P90 de cada cantón quedó fijo con datos hasta junio de 2025, y el volumen baja año a año: con el tiempo, "alta demanda" significa cada vez menos días. La tasa real de alta demanda por semana, que el reporte ya muestra, es la que lo deja ver.
- **El registro vive en el disco del contenedor.** Si el contenedor se reconstruye, `monitoreo/predicciones.jsonl` se pierde. En producción tendría que ir a un volumen (`docker run -v`) o a una tabla del warehouse.
