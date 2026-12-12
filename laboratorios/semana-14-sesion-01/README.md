# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La deriva de datos es cuando cambia lo que le llega al modelo: los datos de entrada ya no se parecen a los del entrenamiento, aunque la relación con lo que predice sea la misma. Ejemplo: en un feriado hay muchos más viajes largos al aeropuerto. La deriva conceptual es cuando cambia la relación entre las entradas y lo que se predice: los mismos datos ahora significan otra cosa. Ejemplo: el aumento de tarifa del 16 de noviembre, el mismo viaje de 10 km ahora cuesta más, aunque el viaje se ve igual.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque el desempeño solo se puede medir cuando llega la verdad, y eso a veces tarda (en el fraude, semanas). La deriva de datos se ve enseguida, con solo mirar lo que entra, así que es una alerta temprana. Y las dos explican por qué el modelo empeoró: no es lo mismo que cambien los clientes a que cambie el mundo. Además, no toda deriva de datos daña al modelo, y la conceptual puede pasar sin que los datos cambien: por eso hay que mirar las dos cosas.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió el precio, no los viajes: desde el 16 de noviembre la tarifa cobrada por kilómetro subió de 3.35 a 4.01 USD (un 20%), y el modelo siguió estimando como antes. Es deriva conceptual: cambia la relación entre lo que llega y lo que hay que predecir, no lo que llega. Mirando solo los viajes no lo hubiera detectado: este laboratorio lo confirma, porque la semana del aumento tiene el mismo PSI que una normal (0.058 y 0.048). Hace falta la verdad, la tarifa cobrada, para ver que el MAE se multiplica por 3.5.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Un PSI bajo pero mayor que 0: una semana de 300 viajes al azar nunca reparte exactamente igual que los 2380 de entrenamiento, aunque nada haya cambiado. Esperaba alrededor de 0.05. En 200 semanas normales, el PSI de distancia promedió 0.050 (p95 0.092, máximo 0.121), y el de zona promedió 0.035 (p95 0.080, máximo 0.109). Una alerta por debajo de 0.12 daría falsas alarmas en semanas en que no pasó nada.

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

En la semana de feriado, más viajes al aeropuerto: espero que el PSI suba en las dos features (más viajes largos y más que salen de JFK), y que el MAE cambie poco, porque el modelo vio viajes al aeropuerto al entrenar. En la del aumento, al revés: el PSI igual que una semana normal, porque los viajes son los mismos, y el MAE mucho más alto, porque las tarifas cobradas suben y el modelo no lo sabe. Así fue: el feriado con peso 4 dio un PSI de 0.189 y 0.196 y un MAE de 0.97 (menor que el de prueba, 1.17); el aumento de 20% dio un PSI de 0.077 y 0.062 y un MAE de 4.16.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No, mejoró: con peso 8, el PSI es 0.542 en distancia y 0.419 en zona (más de diez veces el 0.05 de una semana normal), y el MAE baja a 0.94, contra 1.19 en una semana sin cambios. Los viajes al aeropuerto entre JFK y Manhattan tienen tarifa fija de 70 USD, que el modelo acierta casi siempre gracias a `es_tarifa_fija`: una semana con más de esos viajes tiene más viajes fáciles. El PSI mide cuánto cambió lo que llega, no si el modelo se equivoca más: una deriva de datos hacia una zona donde el modelo es bueno no lo empeora.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

0.15. Con ese umbral, ninguna de las 200 semanas normales alerta (0% de falsas alarmas: el máximo normal fue 0.121), y se detecta el 97.5% de las semanas de feriado con peso 4. Con 0.10 se detectan todas, pero el 4% de las semanas normales daría una falsa alarma, unas dos por año. Con 0.20, la detección cae al 71.5%.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% | 0.0456 | 0.0426 | 4.0505 |

El feriado y el aumento son el promedio de las 10 semanas del Paso 4. En la semana normal, el MAE es el máximo de las 200; su promedio fue 1.16. Con peso 8, el feriado llega a un PSI de 0.542 y 0.419 con un MAE de 0.94.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

Después de la semana normal: PSI de 0.053 (distancia) y 0.055 (zona), sin alerta. Después del feriado: 0.258 y 0.221, con alerta. Después del aumento: 0.058 y 0.048, sin alerta. Los cinco pasos de `comprobar.py` dicen `OK`. Medí también el MAE de cada semana con su tarifa cobrada: 1.15, 1.04 y 4.07. La alerta del feriado me sorprendió un poco: es la única que se encendió, y es la semana en que el modelo mejor anduvo. Y faltó la del aumento, que es la semana en que el modelo se equivoca 3.5 veces más.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La del error por semana de `desempeno.py`: une cada predicción con la tarifa cobrada y calcula el MAE, que esa semana sería unas 3.5 veces el de referencia (4.07 contra 1.17). Tarda más porque necesita la verdad: la tarifa cobrada existe recién cuando el viaje termina, y el MAE de la semana, cuando termina la semana. El PSI, en cambio, se puede calcular con cada viaje que pide la app, antes de que empiece.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Con las dos alertas, cada semana:

| alerta de deriva (PSI) | alerta del MAE | qué pasa | qué hace el equipo |
|---|---|---|---|
| no | no | nada | nada |
| sí | no | deriva de datos que no daña al modelo (como el feriado) | revisa que no sea un error de datos, anota el cambio y sigue mirando el MAE las semanas siguientes; no reentrena |
| sí | sí | deriva de datos que daña al modelo | reentrena con datos recientes, que incluyan lo nuevo |
| no | sí | deriva conceptual (como el aumento) | reentrena con las tarifas cobradas después del cambio; mientras tanto, si se sabe la causa (un aumento de 20%), corrige las estimaciones |

La alerta de deriva avisa antes, el mismo día; la del MAE confirma, cuando llega la verdad. Ninguna de las dos alcanza sola.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana con muchos más viajes de noche: con los viajes de entre las 0 y las 5 de la mañana 8 veces más probables, el PSI de distancia (0.055) y de zona (0.025) queda igual que en una semana normal (0.051 y 0.033), porque el monitor no mira la hora. El modelo empeora un poco: un MAE de 1.29, frente a 1.19, un 8% más. En cambio, una semana con 8 veces más viajes hacia Brooklyn sí se ve, aunque el monitor no mira el destino: esos viajes son más largos, y el PSI de distancia sube a 0.218. Lo mismo con una semana con 8 veces más pagos en efectivo: el monitor no lo ve (0.061 y 0.049), y el MAE casi no cambia (1.20).

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

Simulación: [`monitoreo/simular_deriva.py`](../../psets/proyecto/monitoreo/simular_deriva.py), con la tabla en [`deriva_simulacion.csv`](../../psets/proyecto/monitoreo/deriva_simulacion.csv) y la referencia en [`servicio/referencia_deriva.json`](../../psets/proyecto/servicio/referencia_deriva.json). Monitor: [`servicio/deriva.py`](../../psets/proyecto/servicio/deriva.py), en la ruta `/deriva`, con sus pruebas en [`servicio/test_api.py`](../../psets/proyecto/servicio/test_api.py). Umbrales y lo que no ve: sección "Deriva" de [`docs/monitoreo.md`](../../psets/proyecto/docs/monitoreo.md).

**Deriva de datos:** la más probable es que dejen de llegar datos: un cantón cuyo envío diario falla y aparece con 0 emergencias (el proyecto ya depende de un portal que publica con retraso). Empeora el modelo, aunque no mucho: con el 30% de los cantones en 0, el ahorro frente a no alertar baja de 10.2% a 8.3%, y el recall de 0.158 a 0.129. El monitor lo ve claro en `n_emergencias` (PSI de 0.587, contra un máximo de 0.012 en 59 semanas reales). Otra deriva probable, una temporada de mucha actividad (lluvias, fiestas), no empeora al modelo: lo mejora (ahorro de 19.2%).

**Deriva conceptual:** que cambie cuántas emergencias registra el ECU 911 por el mismo hecho, por ejemplo con un canal nuevo de reporte o una forma distinta de contar. Lo que el modelo ve no cambia, y el PSI tampoco, pero con un 20% más de registros los días de alta demanda pasan de 7.8% a 21.9% y el recall baja de 0.158 a 0.098. La AP engaña en ese caso: sube a 0.42, porque depende de cuántos casos positivos hay. Otra deriva conceptual que ya está pasando: el volumen baja año a año, y el umbral P90 de cada cantón quedó fijo desde junio de 2025.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

Primero, mirar qué feature se salió y si es un error de datos: si es `n_emergencias`, lo más probable es que un envío haya fallado, y eso se arregla en el pipeline, no en el modelo. Si los datos están bien y la métrica sigue igual, no reentreno: es una deriva de datos que no daña al modelo, como la semana de alta actividad de la simulación (PSI más alto, y el modelo ahorra más). Lo dejo anotado, sigo mirando el recall y el ahorro las semanas siguientes, cuando llega la verdad, y si el cambio se vuelve permanente, actualizo la referencia del monitor para que deje de alertar por algo que ya es normal.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

Cambia qué número abre la conversación. A otro científico de datos le importa cómo se midió y qué tan confiable es; a quien paga, qué decisión habilita y cuánto le ahorra, en sus palabras y sin siglas.

- **A un científico de datos:** "El bosque en producción tiene una AP de 0.233 en el periodo de prueba, lo validamos con un esquema temporal, y lo vigilamos con un PSI por feature y el recall semanal, que llega con tres días de retraso."
- **A quien paga:** "El modelo avisa con tres días de anticipación qué cantones van a tener un día de emergencias fuera de lo normal, y con eso el costo de no estar preparados baja alrededor de un 10% frente a no tenerlo."
