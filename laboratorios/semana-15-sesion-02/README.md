# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, la validación no dependía de la fecha: era una de cada cinco reservas (`id_reserva % 5 = 0`), así que empezaba el 1 de julio de 2015, el primer día del dataset, y el entrenamiento llegaba hasta el 30 de abril de 2017. Un modelo que se usa por primera vez el 1 de enero de 2017 habría entrenado con las reservas que llegan de enero a abril de 2017, y con si se cancelaron o no: eso todavía no existe ese día. Además, validar con reservas al azar mezcladas con las de entrenamiento mide qué tan bien el modelo repite el pasado, no qué tan bien predice el futuro. Con el período por fecha, el entrenamiento va hasta el 31 de diciembre de 2016 (78.589 reservas, 36.2% canceladas), la validación de enero a abril de 2017 (18.442, 36.5%) y la producción de mayo a agosto de 2017 (22.177, 40.6%).

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

`reservation_status`. Es la respuesta misma con otro nombre: `Canceled` (42.992 reservas) y `No-Show` (1.206) son siempre `is_canceled = 1`, y `Check-Out` (75.010) siempre 0. Con ella, los dos modelos aciertan todo: costo 0, recall 1.0 y precisión 1.0, contra 673.600 € sin modelo. Su valor se conoce cuando la reserva se cancela (en promedio 88 días antes de la llegada, hasta 526) o cuando el huésped se va (`Check-Out`, en promedio 3.4 días después de llegar). El lunes en que se decide qué sobrevender, para las reservas que siguen vivas todavía no se sabe cómo van a terminar.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el bosque aleatorio, con umbral 0.5: 421.900 € de costo en validación (recall 0.581, precisión 0.849). La línea base (regresión logística) queda en 444.200 €, con umbral 0.55. Sin modelo, sin sobrevender nunca, la validación cuesta 673.600 €: el bosque ahorra 251.700 €, un 37.4%.

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [ ] Vi la versión, su etiqueta `umbral` y su corrida en la pestaña **Models** de MLflow.
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque `registrar.py` solo mira la última ejecución de `entrenar.py`: filtra las corridas por el parámetro `ejecucion` más reciente (00:10:20), y las de costo 0 son de la ejecución anterior (00:09:44), la que todavía entrenaba con `reservation_status`. Si eligiera entre todas, ganaría una corrida con fuga. Las columnas del modelo de `produccion` están en su corrida: en la pestaña **Models**, la versión 1 de `cancelaciones-hotel` enlaza a la corrida del bosque, y su parámetro `columnas` las lista (las 13 numéricas y 9 categóricas, sin `reservation_status`).

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 de agosto tiene 1.089 llegadas, y se sobrevenden 236 (el 21.7%). Haría falta puntuar en línea si la decisión se tomara reserva por reserva, apenas entra: por ejemplo, si el hotel quisiera revender la habitación el mismo día en que llega una reserva de última hora (que no existe el lunes), o ajustar el precio o pedir un depósito al momento de reservar según el riesgo de cancelación. Mientras la decisión sea una vez por semana, sobre llegadas que ya se conocen, el lote del lunes alcanza.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Decía `PASSED`: `3 passed`. No prueba nada porque la prueba no tenía ningún `assert`: solo falla si `puntuar` lanza un error, así que pasaría aunque `sobrevender` fuera siempre `False` o ignorara el umbral. Con los `assert`, lo comprobé: si `puntuar` devuelve `sobrevender` siempre en `False`, la prueba falla.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

Julio y agosto dicen `ajustar`. Julio, por las dos condiciones: el PSI de `lead_time` fue 0.308 (más que 0.25) y el recall bajó a 0.473 (menos que 0.85 × 0.581 = 0.494). Agosto, solo por el recall: 0.436, con un PSI de 0.227. Ningún mes dice `retirar`: el modelo costó menos que no usarlo todos los meses. Pero el ahorro se achica: mayo ahorró 116.900 € (42.3%), junio 92.400 € (37.9%), julio 30.600 € (15.4%) y agosto 34.200 € (18.9%). En los cuatro meses, 274.100 € (30.5%: 625.700 € con modelo, 899.800 € sin modelo).

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

Sobre todo, el verano. El entrenamiento mezcla meses en los que se reserva con muy distinta anticipación: en enero y febrero, la mediana de `lead_time` es 16 días; en todo el entrenamiento, 65. Comparado con todo el entrenamiento, cualquier julio sale distinto: julio de 2016 ya daba un PSI de 0.234. Compararía julio de 2017 con los julios anteriores (2015 y 2016): contra ellos, el PSI baja de 0.308 a 0.076, por debajo del umbral. Con esa referencia, julio diría `ajustar` solo por el recall. Igual queda un cambio real, menor: la mediana de anticipación de julio de 2017 fue 148 días, contra 110 en los julios anteriores.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Salen para revisar julio y agosto. De cada 100 huéspedes de Portugal que llegaron en julio, se reubicó a 12.8; del resto, a 8.8 (en agosto, 9.6 frente a 6.5). El modelo los marca más porque los portugueses cancelan mucho más (en julio, 54.2% frente a 32.1%), y cuando los marca acierta más (precisión de 0.84 frente a 0.69). Pero el costo de equivocarse lo pagan huéspedes que sí llegaron y fueron mandados a otro hotel por su país. Probé el bosque sin `country`: la diferencia desaparece (en julio se reubica a 2.2 de cada 100 portugueses, contra 8.9 del resto), y el costo sube 14.400 € en validación y 20.600 € en los cuatro meses de producción.

Para decidir hace falta saber si la ley y las políticas del hotel permiten tratar distinto a un huésped por su nacionalidad (en la Unión Europea, una decisión automática que afecta a una persona por un dato así tiene que poder justificarse), y cuánto vale para el hotel ese trato parejo frente a los 20.600 €. No lo decide quien entrena el modelo: lo decide la gerencia, con el área legal. Yo propondría quitarlo, y lo pondría como pedido en la Etapa 6.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo de sobreventa ahorró 274.100 € de mayo a agosto de 2017, pero en julio y agosto ahorró menos de la mitad que en primavera: proponemos mantenerlo, reentrenarlo con el verano de 2017 y quitarle el país del huésped.

**El número que la sostiene, en euros, con su supuesto:**

274.100 € de ahorro en cuatro meses: los errores costaron 625.700 € con el modelo, frente a 899.800 € sin sobrevender nunca (un 30.5% menos). El supuesto: cada huésped reubicado cuesta 200 € y cada habitación que queda vacía cuesta 100 €, y toda reserva que el modelo marca se sobrevende. El ahorro mensual bajó de 116.900 € en mayo a 30.600 € en julio y 34.200 € en agosto.

**La limitación que tienen que conocer:**

El modelo detecta cada vez menos cancelaciones: en mayo encontraba 59 de cada 100, en agosto 44. En verano de 2017 se reservó con más anticipación que en los veranos con que se entrenó (148 días de mediana en julio, contra 110), y el modelo no aprendió de ese verano. Además, reubica a más huéspedes de Portugal que al resto (12.8 frente a 8.8 de cada 100 que llegaron en julio), porque usa el país como dato. Y los 274.100 € dependen de los costos supuestos de 200 € y 100 €: si una reubicación cuesta más, el ahorro es menor.

**El pedido (qué decisión necesitas de ellos):**

Dos decisiones antes de la temporada de 2018: aprobar que el modelo siga y se reentrene en septiembre con los datos hasta agosto de 2017, incluido su verano; y decidir, con el área legal, si el modelo puede usar el país del huésped. Quitarlo hubiera costado 20.600 € más en estos cuatro meses y elimina la diferencia en las reubicaciones.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con `assigned_room_type`, el bosque cuesta 419.200 € en validación (umbral 0.45), contra 421.900 € sin ella: 2.700 € menos, un 0.6%. Lo probé aparte, sin registrarlo en MLflow, para no cambiar la versión de `produccion`. El tipo de habitación asignada se conoce recién al llegar, en el check-in, y cambia justamente cuando el huésped llega: si la asignada es distinta de la reservada, solo el 7.8% de esas reservas se cancela, contra el 40.3% del resto. Es otra fuga, más chica que `reservation_status`. No la usaría: el lunes, las habitaciones de las llegadas de la semana todavía no están asignadas, y el poco ahorro viene de saber algo que ese día no se sabe.
