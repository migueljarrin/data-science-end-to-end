# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Hay que saber quién es la audiencia: qué tanto sabe de datos, qué le importa, qué decisión tiene que tomar con lo que le muestres y cuánto tiempo tiene. No es lo mismo hablarle a otro científico de datos que a un gerente. Con la jerga técnica, la recomendación es evitarla o traducirla a palabras del negocio: en vez de decir "el recall es 0.17", decir "avisamos 17 de cada 100 días complicados". Si hay que usar un término, se explica con un ejemplo o una comparación simple.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Dice que hay que contarlas, no esconderlas: decir con honestidad qué no puede hacer el modelo y qué tan seguros estamos, pero sin que eso tape el mensaje principal. Eso hace que la audiencia confíe más, y que no tome decisiones esperando algo que el modelo no da. Ayuda usar rangos en vez de un número exacto, o decir "en la mayoría de los casos".

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

"El bosque en producción tiene una AP de 0.233 en el periodo de prueba, validado por fecha, y lo vigilamos con un PSI por feature y el recall semanal, que llega con tres días de retraso."

"El modelo avisa con tres días de anticipación unos 21 días por semana en que un cantón va a tener emergencias fuera de lo normal, y con eso el costo de no estar preparados baja un 11% frente a no tenerlo."

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

El porcentaje de pasajeros que pagan más de 20% sobre la tarifa que les anunció la app: pasó de 3 y 6 de cada 100 en las dos primeras semanas a 47 y 46 de cada 100 desde el 16 de noviembre. Ese número ella lo entiende sin explicación, y es justo el que genera reclamos (la Semana 11 definió el reclamo como pagar más de 20% sobre lo estimado). También le serviría la diferencia promedio: desde el 16, cada pasajero paga en promedio 4.2 USD más de lo que le anunciamos.

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

- **La métrica:** el técnico muestra el MAE en dólares por viaje; el ejecutivo, el porcentaje de pasajeros que pagaron más de 20% sobre lo anunciado.
- **El título:** el técnico dice qué se mide ("MAE por semana y tipo de tarifa, versión 1"); el ejecutivo dice la conclusión ("Desde el 16 de noviembre, 47 de cada 100 pasajeros pagan más de 20% sobre la tarifa que les anunciamos").
- **La cantidad de series:** el técnico tiene dos (taxímetro y tarifa fija) más una línea de referencia (el MAE de prueba, 1.17); el ejecutivo, una sola serie.
- **Los colores:** en el técnico, un color por tipo de tarifa; en el ejecutivo, gris para las semanas normales y rojo para las dos semanas del problema.
- **Los ejes y la leyenda:** el técnico tiene eje vertical con unidad, leyenda y referencia; el ejecutivo no tiene eje vertical ni leyenda: el valor está escrito sobre cada barra.
- **El detalle:** el técnico separa por tipo de tarifa, y deja ver que el problema está solo en el taxímetro (el MAE pasa de 1.4 a 4.7, mientras la tarifa fija sigue bajo 0.5); el ejecutivo no lo separa, porque a ella le importa el pasajero, no el tipo de tarifa.

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Desde el 16 de noviembre, el error de la versión 1 se triplicó solo en los viajes con taxímetro: el modelo subestima unos 4.7 USD por viaje.**

![Gráfico técnico](starter/ejercicio1/grafico_tecnico.png)

- Qué se midió: el MAE semanal de la versión 1 sobre los 1156 viajes de noviembre, separado por tipo de tarifa.
- Cómo: cada predicción unida por su id con la tarifa cobrada; el MAE de prueba (1.17) como referencia.
- Qué se concluye: con taxímetro, el MAE pasa de 1.3-1.4 a 4.7-4.6 USD; con tarifa fija sigue bajo 0.5. Es deriva conceptual: los viajes no cambiaron, cambió lo que se cobra.
- Limitación: son 4 semanas, de 239 a 318 viajes cada una, y la causa (un aumento de la tarifa por kilómetro) se infiere de los datos; falta confirmarla.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Desde el 16 de noviembre, casi la mitad de los pasajeros paga más de 20% sobre la tarifa que les anunciamos.**

![Gráfico ejecutivo](starter/ejercicio1/grafico_ejecutivo.png)

- Qué pasó: subió la tarifa por taxímetro y la app sigue anunciando los precios de antes: 47 de cada 100 pasajeros pagan más de 20% sobre lo anunciado, contra 3 de cada 100 a principios de mes.
- Qué cuesta: en dos semanas, los pasajeros pagaron 2.305 USD más de lo que les anunciamos, y cada uno de esos viajes es un posible reclamo.
- Qué recomendamos: actualizar el modelo con las tarifas nuevas esta semana y, mientras tanto, subir un 20% las estimaciones de los viajes con taxímetro.
- Qué necesitamos de ella: confirmar con la ciudad la fecha y el monto del aumento, para ajustar el modelo con el dato oficial.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

"La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal." Los cinco pasos de `comprobar.py` dicen `OK`. Dice cuánto costó, pero no deja decidir nada: le falta qué pasó (el modelo dejó de detectar la mayoría de los fraudes: los no detectados pasaron de 17-19 por semana a 55), qué recomendamos hacer y cuánto cuesta hacerlo, qué necesitamos de ella, y qué pasa si no se hace nada (un mes así cuesta 5.968 USD más que uno normal). Tampoco dice que es una semana de hace casi un mes: los fraudes se confirman hasta 21 días después.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

Desde el 16 de noviembre, el modelo de fraude deja pasar casi tres de cada cuatro fraudes, y esa semana el fraude que no detectamos y las revisiones costaron 2.359 dólares, 2,7 veces una semana normal (867). Si sigue así, cada mes nos cuesta unos 6.000 dólares más que uno normal. Recomendamos reentrenar el modelo esta semana con los fraudes confirmados de noviembre y, mientras tanto, mandar a revisión más pagos, a 3 dólares cada revisión. Necesitamos su aprobación para el reentrenamiento y para las horas extra del equipo de revisión. El riesgo que queda: los fraudes se confirman hasta 21 días después, así que lo que pasó desde el 23 de noviembre todavía no se puede medir, y las alertas de esa semana sugieren que el problema sigue.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

En los dos, distinto. En el técnico va completo: "costo supuesto de 40 USD por fraude no detectado y 3 por revisión, de la Semana 11". En el ejecutivo va en pocas palabras junto al número ("con un costo estimado de 40 dólares por fraude no detectado"), porque la gerente tiene que saber que es una estimación antes de decidir con él, aunque no necesite el detalle.

Si fuera 20 dólares, el costo de la semana del 16 bajaría a 1.259 USD (55 × 20 + 53 × 3), frente a 507 de una semana normal: 2,5 veces, casi la misma proporción. Un mes así costaría unos 3.000 dólares más en vez de 6.000. La recomendación de reentrenar se mantiene, porque la caída es la misma, pero es menos urgente. La medida transitoria de mandar a revisión más pagos conviene menos: cada revisión sigue costando 3 dólares, y cada fraude detectado ahorra la mitad.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

Diapositivas: [`docs/resultados_tecnico.pdf`](../../psets/proyecto/docs/resultados_tecnico.pdf) y [`docs/resultados_ejecutivo.pdf`](../../psets/proyecto/docs/resultados_ejecutivo.pdf), generadas con [`docs/diapositivas_resultados.py`](../../psets/proyecto/docs/diapositivas_resultados.py) para que cada número salga de los datos y se regeneren si cambia el modelo.

Los 21 días de alta demanda anticipados por semana (y las 55 alertas por semana, de las que se cumplen 21). Salen de la matriz de confusión del periodo de prueba con el umbral 0.66: el modelo anticipó 1260 de los 7472 cantón-días de alta demanda y dio 2076 falsas alarmas en 424 días (60.6 semanas), así que 1260 / 60.6 ≈ 21 por semana. La versión técnica dice lo mismo como recall (0.169) y precisión (0.378), que no le dicen nada a quien decide; "21 días por semana" es la unidad de quien planifica turnos.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Que el modelo no avisa la mayoría de los días de alta demanda. En la técnica: "recall bajo" y "recall 0.169" con el umbral 0.66. En la ejecutiva: "no avisa la mayoría de esos días (de cada 6, avisa 1)", junto con que no detecta picos dentro del mismo día y no reemplaza el criterio de quien planifica. También quedó en las dos que los datos llegan tarde: en la técnica, "con el portal mensual, la verdad tarda de 10 a 40 días"; en la ejecutiva, como un pedido: "necesitamos los conteos diarios del ECU 911 (hoy llegan una vez al mes)".

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Lo apagaría si deja de ahorrar: si durante cuatro semanas seguidas con verdad cuesta lo mismo o más que no alertar nunca (el ahorro de `monitoreo/desempeno.py` en 0 o negativo), o si su recall cae por debajo de la regla de línea base ("t+3 igual que t−4"), que no necesita modelo. Lo pausaría, sin apagarlo del todo, mientras la alerta de deriva diga que dejaron de llegar datos (`n_emergencias` fuera de su umbral): con conteos en 0, las alertas no son confiables. Tendrían que enterarse, antes que nadie, quienes planifican los turnos del ECU 911, que usan las alertas: tienen que saber que, mientras tanto, planifican sin ellas. Después, quien aprobó el uso del modelo y el equipo de datos que lo mantiene.
