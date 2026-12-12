# Semana 9, Sesión 1: Ingeniería de características: principios aplicados

> Objetivo de la sesión: explicar por qué una misma variable cruda puede necesitar codificaciones distintas según el modelo que la consuma, y diseñar al menos dos features derivadas para el dataset de tu proyecto.

**Lectura previa de esta sesión:** ["Feature Engineering that Makes Business Sense"](https://towardsdatascience.com/feature-engineering-that-makes-business-sense-419b9403236e/), Towards Data Science.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Chip Huyen (O'Reilly, 2022), Capítulo 5: Feature Engineering.

## Requisitos antes de esta sesión

pandas y matplotlib, de la sesión pasada. numpy se instala junto con pandas; verifica con:

```
python3 -c "import numpy; print(numpy.__version__)"
```

Ten a mano tu notebook de exploración de la Semana 8, Sesión 2: las features de hoy salen de tus 3 hallazgos.

Los laboratorios de hoy siguen siendo notebooks: diseñar una feature es probar varias ideas y mirar cuál aporta. La próxima sesión, las features que se queden pasan a un script, que es lo que corre en producción.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué diferencia a una feature que tiene sentido de negocio de una que solo mejora una métrica?**

La que tiene sentido de negocio la puedes explicar: sabes por qué ayuda a predecir, porque refleja algo que pasa de verdad (por ejemplo, que en hora pico el taxi se demora más). La que solo mejora la métrica puede ser casualidad o hasta una fuga, nadie sabe explicar por qué funciona y es probable que deje de funcionar cuando cambian los datos. Además, la primera la puede entender y defender alguien del negocio, la segunda no.

**Elige uno de los ejemplos del artículo: ¿qué conocimiento del negocio traduce a una columna, y cómo?**

El que más me quedó es el de qué tan reciente es un cliente: alguien que no compra hace mucho tiempo tiene más probabilidad de irse. Eso pasa a ser una columna como "días desde la última compra", que es simplemente la fecha de hoy menos la fecha de su última compra. Es lo mismo que hicimos con los taxis con `es_tarifa_fija`: el que sabe del negocio sabe que JFK tiene tarifa fija, y eso se vuelve una columna de 0 y 1.

## Pregunta de apertura

La exploración encontró dos patrones que no existen como columnas: la tarifa fija entre JFK y Manhattan, y viajes que cuestan más por kilómetro a ciertas horas. El modelo solo ve columnas. ¿Cómo le das esa información?

Convirtiendo cada patrón en una columna nueva a partir de las que ya existen. Para la tarifa fija, una columna binaria `es_tarifa_fija` que vale 1 cuando el viaje va entre JFK y una zona de Manhattan, sacada de `zona_origen` y `zona_destino`. Para el costo por kilómetro según la hora, columnas derivadas de `fecha_hora_inicio`: la hora, el día de la semana y una bandera `es_hora_pico`. Así el modelo puede aprender que esos viajes se comportan distinto sin tener que adivinarlo.

## Ejercicio 1: features de fecha y hora

Notebook: [`starter/ejercicio1_features_tiempo.ipynb`](./starter/ejercicio1_features_tiempo.ipynb), sobre [`starter/viajes_taxi.csv`](./starter/viajes_taxi.csv), el mismo dataset de la sesión pasada. Ya quita los errores confirmados, convierte `fecha_hora_inicio` y compara la tarifa por kilómetro según la hora pico; faltan 4 `TODO`: hora, día de la semana, fin de semana, hora pico y la hora como ciclo. Córrelo completo una vez antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 4), antes de ver la solución:** si dejas la hora como un número del 0 al 23, ¿qué tan lejos queda la hora 23 de la hora 0 para un modelo que mide distancias entre números? ¿Y en el reloj?

Como número, la hora 23 queda a 23 unidades de la hora 0: la máxima distancia posible, como si fueran las horas más diferentes del día. En el reloj están a solo 1 hora. Al convertir la hora en ciclo con `hora_sin` y `hora_cos`, la distancia entre 23 y 0 es 0.26, la misma que entre 12 y 13, mientras que las 0 y las 12, opuestas en el reloj, quedan a 2.0, la máxima distancia.

**Respuesta 2 (TODO 3):** sin el TODO 3, el Paso 4 muestra un solo grupo. Con la hora pico construida, ¿esperas que la tarifa por kilómetro sea más alta o más baja en hora pico? ¿Por qué, si la tarifa depende de la distancia y de la duración?

Más alta. En hora pico hay más tráfico, así que cada kilómetro toma más tiempo, y como la tarifa también cobra por tiempo, cada kilómetro sale más caro. La distancia es la misma; lo que sube es la duración por kilómetro.

**Respuesta 3:** la duración del viaje no existe al pedir el taxi, pero la hora sí. ¿Qué parte de lo que la duración le diría al modelo puede traer `es_hora_pico`?

La duración le diría al modelo cuánto tráfico hubo: un viaje lento por kilómetro cuesta más. Eso no se sabe al pedir el taxi, pero la hora pico lo anticipa. En hora pico (días laborables de 7 a 9 y de 16 a 19), los viajes tardan 3.64 minutos por km frente a 2.79 fuera de ella (+30%), y cuestan 3.52 USD por km frente a 3.22 (+9%). `es_hora_pico` trae la parte "esperada" del tráfico; lo que no puede traer es el tráfico imprevisto de un viaje concreto.

**Lo que confirmó la salida, TODO por TODO:**

Paso 4, tarifa por km (mediana, sin viajes de 70 USD ni de distancia 0): 3.22 USD fuera de hora pico y 3.52 en hora pico, un 9% más. Paso 5: las 23 y las 0 están a 23 como número y a 0.26 como ciclo; las 11 y las 12 están a 1 como número y también a 0.26 como ciclo. Como ciclo, dos horas seguidas quedan siempre a la misma distancia, aunque crucen la medianoche.

En mi versión, [`starter/mi_primer_feature_eng.py`](./starter/mi_primer_feature_eng.py), además comprobé la hora pico con una regresión lineal: con solo la distancia explica el 96.7% de la tarifa (R²), y al agregar `es_hora_pico` sube a 97.5%, con un coeficiente de +2.14 USD por viaje en hora pico. Sola, su correlación con la tarifa es casi nula (0.03): aporta en combinación con la distancia, no por sí misma.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: zona, codificación y disponibilidad

Solo o en pareja. Notebook: [`starter/ejercicio2_features_zona.ipynb`](./starter/ejercicio2_features_zona.ipynb), sobre el mismo `viajes_taxi.csv`. Completa los 4 `TODO`. La última celda imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

**Respuesta 1:** ¿cuántos viajes tienen `es_tarifa_fija` en 1, y qué tarifa mínima y máxima tienen? ¿Qué te dice eso sobre lo que un modelo lineal puede aprender con esta columna?

300 viajes, todos con tarifa mínima y máxima de 70 USD. La columna es casi una regla perfecta: cuando vale 1, la tarifa es 70 sin importar la distancia. Pero un modelo lineal suma efectos (`tarifa = a·distancia + b·es_tarifa_fija + ...`), así que no puede apagar el efecto de la distancia en esos viajes y seguiría sumando kilómetros a algo que siempre cuesta 70. Para aprenderlo bien necesita una interacción (`distancia × (1 − es_tarifa_fija)`) o un modelo de árboles.

**Respuesta 2:** ¿cuántas columnas crea one-hot para la zona de origen, y cuántas la codificación ordinal? Si el modelo es una regresión lineal, ¿cuál de las dos usarías, y por qué la otra le da información falsa?

One-hot crea 8 columnas, una por zona; la ordinal, 1 sola columna con valores de 0 (Brooklyn) a 7 (Upper West Side). Para una regresión lineal usaría one-hot. La ordinal le dice al modelo que las zonas tienen un orden y una distancia entre ellas, por ejemplo que Upper West Side (7) es "más" que Harlem (1), o que Midtown (4) está entre JFK (2) y Upper East Side (6). Ese orden es solo alfabético: el modelo aprendería un efecto que crece de zona en zona y que no existe.

**Respuesta 3:** ¿qué columnas del dataset no existen al pedir el taxi? ¿Qué pasaría con el modelo si las usaras para entrenar?

`duracion_min`, `propina` y `metodo_pago` (en un taxi se define al pagar) solo se conocen al terminar el viaje. `distancia_km` es la distancia recorrida; al pedir el taxi solo existe una estimación de la ruta. `tarifa` es el objetivo. Si las usaras para entrenar, el modelo saldría excelente en las pruebas, porque esas columnas ya contienen parte de la respuesta, pero fallaría en producción, donde esos datos todavía no existen (fuga de información).

## Ejercicio 3: dos features para tu proyecto

Usa el mismo archivo de tu exploración de la Semana 8 y copia la plantilla [`plantilla-features/features_proyecto.ipynb`](./plantilla-features/features_proyecto.ipynb) a `psets/proyecto/modelado/`, al lado de tu notebook de exploración. Todo lo que pide este ejercicio queda en el notebook: el código de cada feature, la evidencia y la justificación en las celdas de texto.

### Paso 1: el momento de la predicción (5 minutos)

En la primera celda de texto, escribe qué predice tu modelo y en qué momento: qué información existe en ese instante y cuál todavía no.

El modelo predice, al cierre del día t, si un cantón tendrá demanda alta de emergencias del ECU 911 en t+3 (`y_3 = 1` cuando el conteo de t+3 supera el P90 del cantón para ese día de la semana, calculado solo con entrenamiento). En ese momento existen los conteos hasta t (`n_emergencias` y por servicio), los rezagos y medias previas, el calendario y los feriados futuros (`es_feriado_t3`). Todavía no existen los conteos de t+1 a t+3: `obj_n_emergencias_t3` y `obj_n_emergencias_t7` solo sirven para construir la etiqueta.

### Paso 2: construye las 2 features (15 minutos)

Crea 2 columnas nuevas, derivadas de las existentes, cada una en su celda y con su evidencia (una correlación, una diferencia de promedios). Al menos una tiene que salir de uno de tus hallazgos de la exploración. Si pruebas una idea que no aporta, deja la celda y escribe por qué la descartas: también es evidencia.

Código completo en [`plantilla-features/features_proyecto.py`](./plantilla-features/features_proyecto.py).

```python
# Feature 1: nivel reciente del mismo dia de la semana que t+3, relativo al umbral
emergencias = datos.groupby("cod_canton")["n_emergencias"]
media_mismo_dia_t3 = sum(emergencias.shift(k) for k in [4, 11, 18, 25]) / 4
datos["nivel_vs_umbral_t3"] = media_mismo_dia_t3 / datos["p90_t3"]

# Feature 2: posicion de t+3 respecto a un feriado
datos["momento_feriado_t3"] = np.select(
    [datos["es_feriado_t3"], es_feriado_en(4), es_feriado_en(2)],
    ["feriado", "vispera", "dia_despues"],
    default="normal",
)
```

### Paso 3: justifica cada feature (5 minutos)

Debajo de cada feature: de qué hallazgo o conocimiento del dominio sale, qué evidencia muestra que aporta, y por qué existe en el momento de predecir. Si alguna es categórica, di qué codificación usarías según el modelo que planeas entrenar. Antes de hacer commit, reinicia el kernel y corre todo.

**Feature 1:**

`nivel_vs_umbral_t3`: el promedio de emergencias de los últimos 4 días que caen el mismo día de la semana que t+3 (t−4, t−11, t−18 y t−25), dividido por el P90 del cantón para ese día. Sale de dos hallazgos de la Semana 8: el ciclo semanal (el rezago útil es el del mismo día de la semana que t+3, no `lag_7d`) y la escala entre cantones (dividir por el P90 compara a cada cantón consigo mismo). Evidencia: correlación de 0.132 con `y_3`, mientras que las proporciones contra la media del cantón no pasaban de 0.02. En el quintil más alto, la tasa de alta demanda es 14.9%, frente a 4.8% en el más bajo. En el periodo de prueba la correlación sube a 0.214 (0.106 en entrenamiento). Existe al predecir porque usa solo días pasados, y el P90 es un valor fijo calculado con entrenamiento. Es numérica: se escala.

**Feature 2:**

`momento_feriado_t3`: si t+3 es `feriado`, `vispera` (t+4 es feriado), `dia_despues` (t+2 fue feriado) o `normal`. Sale del conocimiento del dominio: las vísperas de feriado traen viajes, fiestas y más tránsito, y la OBT solo marcaba el feriado (`es_feriado_t3`), no la víspera. Evidencia, tasa de `y_3 = 1`: feriado 19.6% (16.128 días), víspera 13.9% (10.304), día después 8.9% (10.304) y normal 7.4% (386.176). La víspera casi duplica la tasa de un día normal. Existe al predecir porque el calendario de feriados se publica con anticipación. Es categórica: con una regresión logística usaría one-hot, porque la ordinal inventaría un orden entre las categorías; con un modelo de árboles cualquiera de las dos funciona.

**Ruta de tu notebook de features en tu fork:**

_(tu respuesta)_

## Antes de la próxima sesión

**Lectura:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

Para escalar la distancia antes de entrenar, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Solo con los de entrenamiento. Si uso todos los viajes, la media y la desviación incluyen información del conjunto de prueba, que representa datos que el modelo no debería haber visto: es fuga de información. El número puede cambiar poco, pero la evaluación deja de ser honesta y sale más optimista que en producción, donde los datos nuevos no estaban al calcular la media. La media y la desviación aprendidas en entrenamiento se aplican después, sin recalcular, a prueba y a los datos nuevos.
