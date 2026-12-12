# Semana 9, Sesión 2: Pipeline reproducible de features

> Objetivo de la sesión: construir un pipeline de transformación reproducible con scikit-learn (imputación, codificación, escalado) para el dataset de tu proyecto, que evite la fuga de información entre entrenamiento y validación.

**Lectura previa de esta sesión:** ["The Dreaded Antagonist: Data Leakage in Machine Learning"](https://towardsdatascience.com/the-dreaded-antagonist-data-leakage-in-machine-learning-5f08679852cc/), Towards Data Science.

**Referencia de esta sesión:** [Pipelines and composite estimators (documentación oficial de scikit-learn)](https://scikit-learn.org/stable/modules/compose.html).

## Requisitos antes de esta sesión

scikit-learn ya viene en el Codespace. En tu laptop, instálalo con `pip install -r requirements.txt` desde la raíz del repositorio. Verifica con:

```
python3 -c "import sklearn; print(sklearn.__version__)"
```

Este laboratorio usa `sparse_output=False` en `OneHotEncoder`, disponible desde scikit-learn 1.2. El `requirements.txt` del repositorio ya fija una versión posterior.

Ten a mano tu notebook de features de la sesión pasada. Los tres ejercicios de hoy son scripts, no notebooks: un pipeline de preparación es código de producción, que tiene que correr igual cada vez y que otros archivos importan. En el Ejercicio 3, la preparación de tu proyecto pasa del notebook donde la probaste a ese script.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la fuga de información, y por qué un modelo con fuga puede verse excelente en la evaluación y fallar en producción?**

Es cuando el modelo, al entrenarse, usa información que no tendría en el momento real de predecir: algo del futuro, algo que depende de la respuesta, o datos del conjunto de prueba. En la evaluación se ve excelente porque está "haciendo trampa": ya conoce parte de la respuesta. Pero en producción esa información no existe todavía, así que el modelo falla y el error real termina siendo mucho peor del que reportamos.

**El artículo describe varias formas en que se produce una fuga. ¿Cuál de ellas viste la sesión pasada con la duración del viaje?**

La fuga del objetivo (target leakage), o sea usar información del futuro. La duración del viaje solo se sabe cuando el viaje ya terminó, y la tarifa depende mucho de ella. Si la uso para predecir la tarifa, el modelo sale buenísimo, pero cuando el pasajero pide el taxi la duración todavía no existe.

## Pregunta de apertura

Para escalar la distancia, le restas la media y la divides por la desviación estándar. ¿Con qué viajes calculas esa media: con todos, o solo con los de entrenamiento? ¿Cambia algo?

Solo con los de entrenamiento. Si uso todos, la media y la desviación ya tienen información de los viajes de prueba, y la prueba deja de ser datos "nuevos" para el modelo: es una fuga. En este caso cambia poquito (la media de la distancia pasó de 8.50 con todos a 8.56 solo con entrenamiento), pero igual está mal, y con otras transformaciones la diferencia puede ser grande.

## Ejercicio 1: encontrar y corregir la fuga

Archivo: [`starter/ejercicio1_fuga.py`](./starter/ejercicio1_fuga.py), sobre [`starter/viajes_features.csv`](./starter/viajes_features.csv): los viajes de taxi con las features de la sesión pasada, sin los errores confirmados, y con la distancia 0 y los 0 pasajeros marcados como faltantes. La primera parte del script es el código de un compañero: imputa y escala la distancia y los pasajeros con todo el dataset, después divide en entrenamiento y prueba, y entrena una regresión lineal. La segunda parte es la versión correcta, con 3 `TODO`. Córrelo una vez antes de tocar nada:

```
cd laboratorios/semana-09-sesion-02/starter
python3 ejercicio1_fuga.py
```

**Respuesta 1, antes de ver la solución:** en la versión del compañero, ¿en qué línea entra el conjunto de prueba al entrenamiento? ¿Qué número de la salida lo delata?

En la línea `X_preparado = escalador.fit_transform(imputador.fit_transform(X))`: imputa y escala con todo `X` antes de dividir, así que la mediana y la media salen también de los viajes de prueba. Lo delata "Filas que vio el escalador: 2975": son todos los viajes, y si solo viera el entrenamiento serían 2380.

**Respuesta 2 (TODO 1 y 3):** sin resolver, la versión correcta dice que tiene 2975 filas de prueba. ¿Qué está midiendo ese error, si prueba y entrenamiento son las mismas filas?

Está midiendo qué tan bien el modelo se ajusta a los mismos datos con los que aprendió, no qué tan bien predice viajes nuevos. Es como tomar un examen con las mismas preguntas que estudiaste: la nota sale buena, pero no dice nada de lo que sabes de verdad.

**Respuesta 3:** ¿cuánto esperas que cambie el error absoluto medio en prueba al corregir la fuga? Si casi no cambia, ¿significa que no había fuga?

Esperaba que cambiara poco, porque la fuga aquí es solo la mediana y la media de dos columnas, y con casi 3000 viajes no se mueven mucho. Y así fue: 2.5375 con fuga y 2.5373 sin fuga. Pero que casi no cambie no significa que no había fuga: el escalador sí vio las 2975 filas. Simplemente aquí la fuga fue pequeña; con otras cosas (por ejemplo, usar la duración del viaje) la diferencia sería enorme. El error está mal hecho aunque el número salga parecido.

**Lo que confirmó la salida, TODO por TODO:**

- Versión del compañero: el escalador vio 2975 filas (todas), con media de distancia 8.5034, y el error absoluto medio en prueba fue 2.5375.
- Versión correcta: el escalador vio 2380 filas (solo entrenamiento), con media de distancia 8.5576. La prueba tiene 595 filas y el error absoluto medio fue 2.5373.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el pipeline completo

Solo o en pareja. Archivo: [`starter/ejercicio2_pipeline.py`](./starter/ejercicio2_pipeline.py), sobre el mismo `viajes_features.csv`. Completa los 5 `TODO`: división, `ColumnTransformer` con tres grupos de columnas, `fit` solo con entrenamiento, verificación de las medianas, y un viaje desde una zona que el entrenamiento nunca vio. Al final, el script imprime una comprobación por TODO: complétalos hasta que todas digan `OK`.

```
python3 ejercicio2_pipeline.py
```

**Respuesta 1:** ¿cuántas columnas quedan después de preparar los datos? Explica de dónde sale ese número a partir de los tres grupos de columnas.

Quedan 25 columnas: las 2 numéricas (distancia y pasajeros), más 18 del one-hot de las categóricas (8 zonas de origen, 8 zonas de destino y 2 métodos de pago), más las 5 que ya estaban listas y pasan sin cambios. 2 + 18 + 5 = 25.

**Respuesta 2:** ¿las medianas que aprendió el imputador coinciden con las de entrenamiento o con las de todo el dataset? ¿Qué demuestra eso?

Coinciden con las de entrenamiento: el imputador aprendió 6.94 km y 1 pasajero, igual que las medianas de entrenamiento, y en todo el dataset la distancia daba 6.93. Eso demuestra que el pipeline aprendió solo con entrenamiento: la prueba no se "coló" en la preparación, así que no hay fuga.

**Respuesta 3:** ¿qué le pasa al viaje desde el Bronx? ¿Qué habría pasado con `pd.get_dummies` aplicado por separado a ese viaje?

Como el Bronx no estaba en el entrenamiento, el `OneHotEncoder` con `handle_unknown="ignore"` pone todas las columnas de zona de origen en 0 (salió 0), y el viaje se puede predecir igual, sin error. Con `pd.get_dummies` aplicado solo a ese viaje habrían salido 10 columnas, con nombres como `zona_origen_Bronx`, que no coinciden con las 25 que espera el modelo. Habría dado error, o peor, las columnas se habrían mezclado en otro orden.

## Ejercicio 3: el pipeline de tu proyecto, como script

Copia la plantilla [`plantilla-pipeline/pipeline_proyecto.py`](./plantilla-pipeline/pipeline_proyecto.py) a `psets/proyecto/modelado/`, al lado de tu notebook de features. Desde la próxima sesión, tus notebooks de modelos importan este archivo en vez de copiar su código:

```python
from pipeline_proyecto import cargar_y_dividir, construir_preparacion
```

### Paso 1: pasa tus features a `agregar_features` (5 minutos)

Copia de tu notebook de la sesión pasada solo las líneas que construyen tus 2 features, dentro de la función `agregar_features`. Sin gráficos, sin `print` y sin las celdas que usaste para probar ideas: esas se quedan en el notebook, como evidencia de por qué elegiste cada feature.

### Paso 2: clasifica tus columnas (5 minutos)

Escribe qué columnas son numéricas, cuáles categóricas y cuáles ya están listas, y cuál es el objetivo. Deja fuera toda columna que no exista al momento de predecir.

_(tu clasificación)_

### Paso 3: decide cómo dividir (5 minutos)

¿Tu modelo predice el futuro a partir de filas con fecha? Si sí, divide por fecha dentro de `cargar_y_dividir`; si no, al azar. Justifica.

_(tu decisión)_

### Paso 4: corre el script (10 minutos)

Desde una terminal, en `psets/proyecto/modelado/`:

```
python3 pipeline_proyecto.py
```

Si corre de principio a fin en una terminal nueva, sin el notebook abierto, otro código ya lo puede importar. Anota la forma de los conjuntos de entrenamiento y prueba ya preparados, y la lista de columnas que produce.

_(lo que imprimió tu script)_

## Antes de la próxima sesión

**Lectura:** ["Ensembles in Machine Learning"](https://towardsdatascience.com/ensembles-in-machine-learning-9128215629d1/), Towards Data Science.

Ya tienes los datos listos para entrenar. Si entrenas dos modelos sobre el mismo conjunto y uno da un error mucho menor en entrenamiento que en prueba, ¿qué le está pasando?

Se está sobreajustando (overfitting): se aprendió de memoria los datos de entrenamiento, incluido el ruido, en vez de aprender el patrón general. Por eso le va muy bien con lo que ya vio y mal con viajes nuevos.
