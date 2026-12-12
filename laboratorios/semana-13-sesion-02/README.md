# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

Porque el servicio puede estar "sano" (responde rápido, sin errores) y aun así el modelo puede estar prediciendo mal: técnicamente todo funciona, pero las predicciones empeoran. Además hay que medir el desempeño del modelo cuando llega la verdad (precisión, recall o RMSE), indicadores de negocio relacionados (ventas, clics), si cambian los datos de entrada o las predicciones (drift), y la salud del pipeline de datos, por ejemplo si de repente hay menos predicciones exitosas.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

Usar el drift como señal de alerta mientras no hay verdad: el drift de las predicciones (si cambia cómo se distribuyen las salidas del modelo), el drift de los datos de entrada (si lo que llega ya no se parece a lo del entrenamiento, que puede avisar de un cambio de concepto) y el drift por cada feature. No dicen si el modelo está mal, pero sí que algo cambió y que hay que revisar.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Se degrada sin dar ningún error: la latencia, el código 200, `/salud` y la versión siguen bien, porque miden el servicio, no las predicciones. El modelo aprendió una relación entre las features y el objetivo, y si el mundo cambia esa relación, sigue respondiendo con la vieja. Me enteraría guardando cada predicción con un identificador y uniéndola después con lo que de verdad pasó (la tarifa cobrada, el conteo real de emergencias) para medir el error por semana. Es lo que muestra el Ejercicio 1: desde el 16 de noviembre el error se multiplica por 3.7 y ninguna métrica del sistema cambia.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

`/metricas` devuelve `{}` y `desempeno.py` termina con `No hay predicciones.jsonl: el servicio no esta guardando sus predicciones.` Lo único que se puede afirmar es que los 1156 viajes recibieron una tarifa (lo dice el simulador, no el servicio). No sé cuánto tardó, si hubo errores, ni si las tarifas se parecieron a las que se cobraron: el servicio responde, pero está ciego.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

Una latencia p95 de unos 20 ms (cada predicción es una fila por una red chica, sin red de por medio) y 3 errores de validación: las tres peticiones mal formadas que manda el simulador al final. No espero que la latencia cambie entre semanas: el modelo y el tamaño de cada petición son los mismos todo el mes. Igual no lo podría ver: `/metricas` resume todo el mes junto, sin fechas. Salió p50 de 11.19 ms, p95 de 18.71 ms, 1159 peticiones, 3 errores de validación y 0 de servidor.

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

Para unir cada cobro con la predicción exacta que lo estimó: el sistema de cobros guarda el `id_prediccion` junto a la tarifa cobrada, y `desempeno.py` los une por ese id. Con solo la fecha y la tarifa estimada, la unión sería ambigua: hay viajes que empiezan en el mismo minuto (los dos primeros de noviembre salen a las 00:14) y tarifas estimadas que se repiten, así que no sabría qué cobro corresponde a qué predicción. Además perdería la versión del modelo y la entrada, que hacen falta para saber qué modelo se equivocó y con qué datos.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

Si el mundo no cambió, un MAE parecido al de prueba en todas las semanas, alrededor de 1.17. Salió 1.18 y 1.34 las dos primeras semanas, pero 4.29 y 4.30 desde el 16 de noviembre: 3.7 veces la referencia.

**Lo que mostró el monitoreo:**

Sistema: 1159 peticiones, latencia p50 de 11.19 ms y p95 de 18.71 ms, 3 errores de validación y 0 de servidor.

| semana | viajes | MAE | veces la referencia |
|---|---|---|---|
| 2 de noviembre | 291 | 1.1792 | 1.01 |
| 9 de noviembre | 318 | 1.3403 | 1.15 |
| 16 de noviembre | 308 | 4.2916 | 3.67 |
| 23 de noviembre | 239 | 4.3042 | 3.68 |

Desde el 16, el modelo subestima: el error promedio con signo (cobrada menos estimada) pasa de 0.16 a 4.23 USD. Los viajes que llegan no cambiaron (distancia media, proporción en hora pico y desde JFK parecidas), pero la tarifa cobrada por kilómetro subió de 3.35 a 4.01 USD mientras el modelo sigue estimando 3.40. Las pruebas pasan (`2 passed`).

Ojo con el `0` de errores de servidor: el middleware del ejercicio solo cuenta las respuestas que vuelven de `call_next`. Si la ruta lanza un error, el 500 se arma fuera del middleware y no se cuenta. Lo comprobé con una ruta que falla: quien llama recibe 500 y el middleware no registra nada. En el servicio de mi proyecto el middleware atrapa la excepción para contarla.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

La de latencia es de sistema (el 10 de noviembre la latencia p95 fue de 78.2 ms, contra unos 6 ms los demás días). Las otras dos son de modelo: la tasa de alertas (indirecta, en las semanas del 16 y del 23) y el recall (la semana del 16 detectó el 27.6% de los fraudes, contra el 66.1% de referencia). No coinciden: el día lento cae en la semana del 9, que tuvo un recall normal (0.736), y la caída del recall es la semana siguiente. Un problema de sistema y uno de modelo son independientes: uno no avisa del otro.

**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

La tasa de alertas mostró el problema la semana del 16: mandó a revisión el 5.0% de los pagos, contra el 7.6% de referencia (ya el lunes 16 fue 5.3%), y se pudo ver ese mismo día o, a más tardar, al cerrar la semana el 22. El recall lo confirmó recién el 13 de diciembre, cuando maduró esa semana (su domingo, el 22, más 21 días): bajó a 0.276. La tasa de alertas sola no alcanza porque menos alertas puede significar dos cosas: que hubo menos fraudes (y el modelo está bien) o que el modelo dejó de reconocerlos. Sin la verdad no se pueden distinguir.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?

Porque todavía no está madura: su domingo es el 29, y los fraudes pueden confirmarse hasta 21 días después, el 20 de diciembre. Al 14 de diciembre se confirmaron 66 de los 82 fraudes que tendrá esa semana. Un recall calculado hoy dejaría fuera 16 fraudes, y daría un número que cambia cada día hasta el 20.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

Con `HOY` en el 30 de noviembre, solo la semana del 2 tiene recall (0.767): es la única madura (domingo 8 más 21 días, el 29 de noviembre). Las alertas de ese día son la de latencia y las dos de tasa de alertas (semanas del 16 y del 23), sin ninguna de recall. La caída del recall de la semana del 16 aparece desde el 13 de diciembre (domingo 22 más 21 días): lo comprobé corriendo el reporte día por día, y el 13 es el primero en que sale, con 21 de 76 fraudes detectados. Lo cambié al correr, sin tocar la constante, para que `comprobar.py` siga diciendo `OK`.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

Servicio instrumentado: [`servicio/api.py`](../../psets/proyecto/servicio/api.py) (middleware, `/metricas` y el registro en `monitoreo/predicciones.jsonl`), con sus pruebas en [`test_api.py`](../../psets/proyecto/servicio/test_api.py). Desempeño: [`monitoreo/desempeno.py`](../../psets/proyecto/monitoreo/desempeno.py), con tres meses de producción simulada ([`simular_produccion.py`](../../psets/proyecto/monitoreo/simular_produccion.py)) y la tabla en [`desempeno_por_semana.csv`](../../psets/proyecto/monitoreo/desempeno_por_semana.csv). Métricas y umbrales: [`docs/monitoreo.md`](../../psets/proyecto/docs/monitoreo.md).

La verdad es si el conteo real del día *t+3* superó el umbral P90 del cantón, y existe cuando ese día cierra: 3 días después de la predicción, si el ECU 911 entrega los conteos cada día. Con el portal público, que publica un archivo por mes, tarda entre 10 y 40 días.

Mientras tanto avisa la tasa de alertas semanal, que se conoce el mismo día del lote. No la comparo con un valor fijo: cambia mucho con el mes (0% en enero de 2026, 11% en diciembre de 2025) y baja año a año, y con una referencia fija daba 8 falsas alarmas en junio y julio. La comparo con el promedio de las 4 semanas anteriores. En la simulación, el 7 de agosto avisó que la semana del 3 alertaba en el 4.4% de los cantón-días, contra el 1.5% de las anteriores: 3 días antes de que la verdad de esa semana estuviera completa (más de un mes antes con el portal). No dice si el modelo acierta: esa semana también hubo más días de alta demanda (8.2% contra 6.6%), y cuando llegó la verdad, el modelo había ahorrado más que nunca (12.7% del costo frente a no alertar).

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Que acierte peor. En los tres meses simulados, las métricas de sistema estuvieron perfectas todas las semanas (0 errores de servidor, 0 cantones desconocidos, latencia estable), mientras la AP semanal se movía entre 0.20 y 0.36. Si la relación entre las features y la alta demanda cambia, el servicio sigue respondiendo rápido, con 200 y con la versión correcta, y solo la AP y el ahorro lo muestran cuando llega la verdad. Lo mismo con fallas que no rompen nada: los umbrales P90 fijos desde junio de 2025 mientras el volumen baja año a año, un lote que mande los conteos de un día corrido (la validación los acepta porque tienen la forma correcta), o una feature que el servicio calcule distinto que el entrenamiento, como el `None` que la Semana 12 cambiaba la tarifa sin ningún error.

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió el precio, no los viajes. Desde el 16 de noviembre la tarifa cobrada por kilómetro subió de 3.35 a 4.01 USD (un 20%, como un aumento de tarifa), mientras los viajes que llegan son los mismos: la distancia media, la proporción en hora pico y desde JFK son parecidas a las de las semanas anteriores. Es un cambio en la relación entre las entradas y el objetivo (concept drift), no en las entradas (data drift). Mirando solo los viajes no lo hubiera detectado: hace falta la verdad, la tarifa cobrada, para ver que el modelo subestima unos 4.2 USD por viaje.
