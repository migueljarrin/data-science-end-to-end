# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

Más o menos: desarrollo (datos y entrenamiento), validación, despliegue, monitoreo y mantenimiento, y al final el retiro. Hay que retirarlo cuando queda obsoleto (el desempeño baja y ya no se recupera, o cambió el negocio), cuando ya no cumple una norma, o cuando hay uno mejor que lo reemplaza. Al retirarlo no es solo apagarlo: hay que tener listo con qué se reemplaza, avisar a quienes lo usan, documentar por qué se retiró, guardar el modelo y sus datos por si hay que auditarlo después, y quitarlo de todos los sistemas donde se usaba.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. "Obsoleto" es muy vago: un lunes cualquiera necesito un número concreto para decir "hoy se apaga". Por eso en `docs/criterio_retirada.md` lo puse con números: retirar si el modelo ahorra 0 o menos frente a no alertar durante 4 semanas seguidas, o mientras no lleguen los datos. Y también quién decide y qué se usa en su lugar. Si no, cada persona interpretaría "obsoleto" a su manera, y el modelo se quedaría prendido mucho tiempo después de dejar de servir.

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

**La de entonces:** lo apagaría si durante cuatro semanas seguidas con verdad cuesta lo mismo o más que no alertar nunca (el ahorro de `monitoreo/desempeno.py` en 0 o negativo), o si su recall cae por debajo del de la regla de línea base ("t+3 igual que t−4"). Lo pausaría mientras la alerta de deriva diga que dejaron de llegar datos. Primero se enteran quienes planifican los turnos del ECU 911; después, quien aprobó el uso del modelo y el equipo de datos.

**La de hoy cambió en dos cosas.** Primero, saqué la condición del recall frente a la regla: al calcularla, la regla ya tiene más recall que el modelo (0.236 frente a 0.169), porque alerta mucho más. Esa condición habría apagado el modelo desde el primer día, aunque el modelo cuesta menos (348.9 frente a 360.0 por cada 1000 cantón-días). La comparación justa es el costo, no el recall. Segundo, agregué una condición por grupo: el modelo casi no avisa a los cantones pequeños (ver Ejercicio 3).

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

Esperaría a la siguiente, como el criterio (`SEMANAS_SEGUIDAS = 2`), pero esa misma semana haría algo: el MAE ya pasó el umbral de ajuste (4.29 frente a 1.76), así que el script dice `ajustar` y se empieza a reentrenar.

- **Si lo apago esa semana:** me protejo de otra semana con casi la mitad de los pasajeros pagando de más. Pero puedo apagarlo por una semana rara que no se repite (un paro, un feriado, lluvias), y quito la estimación a todos, incluidos los viajes con tarifa fija, que seguían bien.
- **Si espero:** confirmo que el problema sigue (la semana del 23 dio 46%, así que sí era un cambio de verdad) y no apago el modelo por ruido. Lo que pierdo es una semana más de pasajeros molestos: unos 46 de cada 100 pagaron más de 20% sobre lo que les anunciamos, y algunos reclamaron o dejaron la app.

Si supiera la causa desde el primer día (el aumento de tarifa del 16 de noviembre), no esperaría: no hay nada que confirmar, y el modelo se entrenó con la tarifa vieja.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No vale igual para todas. El 4.4% es un promedio, y puede esconder una zona donde el modelo falla seguido. El script marca **Harlem**: 10.3% de sus 39 viajes pagaron más de 20% sobre lo estimado, más del doble del total (4.4%). Las otras zonas estaban cerca o por debajo: Upper East Side 6.8%, y JFK y Queens 0%.

Al revisar, encontré que en Harlem el modelo subestima en promedio 0.71 USD por viaje; en las demás zonas el error promedio está cerca de 0. No es porque en Harlem haya más viajes cortos (donde 1 USD ya es más del 20%): tiene menos que el total (10.3% frente a 18.6%). Lo más probable es algo que el modelo no ve, como más tráfico o rutas más largas que la distancia en línea recta. Además, 39 viajes es muy poco: con 4 viajes malos ya pasa del doble. Por eso es para revisar, no para sacar conclusiones.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Ese día el modelo deja de dar la tarifa estimada, y entra el reemplazo acordado de antemano: no se decide en ese momento. Hay que:

1. Cambiar el servicio a la alternativa: un cálculo simple con la tabla de tarifas nueva (banderazo + precio por km según la distancia), o un rango ("entre 12 y 16 USD") en vez de un número exacto.
2. Avisar a quien tiene que enterarse: atención al cliente, que va a recibir preguntas; el equipo de producto; y quien aprobó el modelo.
3. Reentrenar con los viajes desde el 16 de noviembre, y volver solo cuando la versión nueva cumpla el criterio de promoción.

El pasajero ve una tarifa menos precisa, o un rango, con una nota como "tarifa aproximada; el precio final lo da el taxímetro". Es peor que un número exacto, pero mejor que un número exacto equivocado en casi la mitad de los viajes. Los viajes con tarifa fija no cambian, porque su precio no depende del modelo.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

**`esperar`.** El recall está calculado, pero con datos incompletos: un fraude se confirma cuando llega el contracargo, y eso puede tardar hasta 21 días (`DEMORA_MAXIMA`). La semana del 23 termina el domingo 29 de noviembre, así que hasta el 20 de diciembre pueden aparecer fraudes nuevos. Hoy, 14 de diciembre, solo conocemos 66 fraudes de esa semana; si esperamos una semana más, son 82. Con los fraudes que faltan, el recall (0.394) y el costo (1717) cambian, así que todavía no sirven para decidir.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

**Las tarjetas extranjeras:** 244 pagos legítimos, más que el mínimo de 200 para juzgar. De cada 100 compras legítimas con tarjeta extranjera, el sistema manda unas **10** a revisión (9.8%). En el total, unas **3 o 4** de cada 100 (3.5%). Con tarjeta nacional, unas 3 (2.9%).

No es porque las extranjeras tengan mucho más fraude: su tasa de fraude es 5.8%, frente a 4.8% de las nacionales, y el recall es casi igual (0.73 frente a 0.75). Es que el modelo desconfía de ellas: manda a revisión el 13.5% de sus pagos, más del doble que con las nacionales (6.3%).

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

**Ajustar, pero solo para ese grupo; no retirar.** El modelo sigue detectando bien el fraude (recall 0.77 y 0.74, también en las tarjetas extranjeras), así que apagarlo sería perder lo que sí hace bien. Pero tampoco seguiría igual: un turista o un cliente con tarjeta del exterior tiene tres veces más probabilidad de que le bloqueen una compra legítima. Esa persona casi nunca sabe por qué la bloquearon, y es la que menos puede reclamar (no tiene cuenta local ni conoce el proceso). Se puede ajustar, por ejemplo, con un umbral propio para las tarjetas extranjeras, o con features que expliquen mejor por qué un pago extranjero es normal (país, historial de la tarjeta).

**Quién decide:** la gerencia de fraude, que es dueña del modelo, junto con experiencia del cliente (que recibe las quejas) y legal o cumplimiento (tratar distinto por el origen de la tarjeta puede ser discriminatorio). El equipo de datos propone el ajuste, pero no lo decide.

**Qué necesita saber:** cuántas compras legítimas extranjeras se bloquean por semana y cuánto se pierde en ventas abandonadas; cuánto cuesta cada revisión; cuánto fraude más se dejaría pasar si se sube el umbral para ese grupo; y que la tasa de fraude es apenas un poco mayor (5.8% frente a 4.8%), no tres veces mayor como las falsas alarmas.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

La semana del 23 pasa de `esperar` a **`retirar`**. Con `HOY = "2026-12-21"` ya pasaron los 21 días desde el domingo 29 de noviembre, así que la semana es madura. Además, llegaron 16 fraudes más (82 en vez de 66): el recall queda en 0.402 y el costo sube de 1717 a 2056. Ahora pasa el doble de una semana normal (2 × 867 = 1734), igual que la semana del 16 (2359). Son dos semanas seguidas con daño, y el criterio dice que se retira.

La espera cambió la decisión porque los fraudes que faltaban eran justo los que el modelo no vio: cada fraude que se confirma tarde suma 40 al costo si no se detectó. Si hubiéramos juzgado el 14 de diciembre, el costo de 1717 habría quedado justo bajo el umbral, y la decisión habría sido `ajustar` en vez de `retirar`.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

**La condición 6, la de los cantones pequeños.** En el periodo de prueba (que incluye los tres meses de producción simulada), el modelo avisó el 4.2% de los días de alta demanda de los cantones pequeños, frente al 29.3% en los grandes: siete veces menos, mucho más bajo que el mínimo de un tercio. En una ventana típica de 4 semanas, el recall de los cantones pequeños es 0. Respuesta: **ajustar**.

Las demás no se habrían cumplido:

- **Sistema (1):** las 89 noches de la Semana 13 completaron los 224 cantones, sin errores de servidor. Los 3 errores de validación fueron las peticiones mal armadas a propósito.
- **Deriva (2 y 3):** ninguna de las 59 semanas reales pasó los umbrales (máximo 0.012 en `n_emergencias` y 0.120 en `nivel_vs_umbral_t3`).
- **Ahorro (4 y 5):** el promedio de 4 semanas nunca bajó de 5.8% (entre 5.8% y 15.0%).

Y la condición que yo había propuesto la sesión pasada (recall menor que el de la regla) se habría cumplido siempre: por eso la cambié por una de costo.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

**En los cantones pequeños**, el tercio con menos emergencias (unas 3 al día). Por tres razones:

1. **Es donde más falla el modelo:** avisa solo 4 de cada 100 días de alta demanda, frente a 29 en los cantones grandes. Su umbral P90 es bajo (unas 5 emergencias), sus conteos varían mucho, y el modelo nunca les da una probabilidad alta (0.43 en promedio en sus días de alta demanda). Con un mismo umbral de 0.66 para todos, casi nunca los alerta.
2. **Es donde más pesa el error:** un cantón grande tiene varias unidades y puede absorber un día malo sin aviso. Uno pequeño, casi siempre rural, tiene pocas, y un día con el doble de emergencias sin refuerzo significa esperar más por una ambulancia.
3. **Nadie puede reclamar:** quien espera una ambulancia no sabe que existe el modelo ni que su cantón casi nunca recibe alertas.

Miré también las regiones. La Insular tiene el recall más bajo (0.089), pero solo 101 días de alta demanda en 14 meses: no alcanza para juzgarla cada mes. Y lo que se ve por región es, en gran parte, el tamaño del cantón. Por eso elegí el tamaño: tiene casos suficientes en cada ventana (mínimo 25) y explica la causa.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
