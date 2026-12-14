# RL Roulette · Revisión técnica y experimental

**13 de diciembre de 2026 · Rama `main` · Revisión `40f42ae`**

## Dictamen

Priorizaría proteger el historial y hacer comparables las evaluaciones antes de invertir en otro modelo. Una exportación puede destruir la base, una predicción puede recibir crédito por un giro anterior y los scripts de evaluación de agentes pueden volver a usar los resultados del entrenamiento. Cualquiera de esos problemas afecta la interpretación de los resultados.

El proyecto ya tiene una base útil para investigar. La liquidación de apuestas está centralizada, el evaluador temporal separa sesiones y el repositorio conserva resultados desfavorables junto con semillas y hashes. El principal problema de arquitectura es que la CLI, la GUI, los scripts de agentes y el evaluador aplican reglas distintas a las mismas operaciones.

**Decisión sobre los modelos.** En las pruebas sintéticas archivadas, la frecuencia suavizada obtuvo la menor pérdida logarítmica ante un sesgo fijo. Ante una dependencia fuerte entre giros, un control de un solo parámetro que ajusté sobre el pasado superó ampliamente a los modelos entrenados. Es un buen caso para depurar el aprendizaje temporal. El repositorio no trae una base de giros reales ni pesos entrenados con los que comprobar rendimiento en una rueda física.

### Qué corregir primero

| Orden | Riesgo | Cambio mínimo | Criterio de cierre |
|---|---|---|---|
| 1 | Pérdida de datos o acción sobre la ventana equivocada | Proteger destinos de salida y desactivar la reconexión automática por defecto | Una salida inválida conserva íntegros los archivos de entrada. Una captura sin configuración local nunca hace clic |
| 2 | Predicciones liquidadas contra otro giro | Validar la versión de sesión al escribir y reconciliar el historial antes de guardar | En reintentos y escrituras simultáneas coinciden el giro mostrado, el persistido y el evaluado |
| 3 | Comparaciones inválidas de DQN y HH | Separar semillas por fase y usar un único recorrido de prueba por sesión | Cero semillas compartidas entre entrenamiento y prueba. Mismos identificadores y resultados para todos los candidatos |
| 4 | Señales de sesgo espurias y aprendizaje incorrecto | Retirar etiquetas de significancia sin prueba y preservar el estado original de HH | La tasa de falsas alarmas se verifica en simulaciones uniformes. La actualización modifica solo la clave que tomó la decisión |
| 5 | Experimentos difíciles de interpretar | Incorporar controles simples y publicar cobertura por modelo | Se distingue el azar, el sesgo fijo y la dependencia. Los métodos se comparan sobre los mismos giros |

## 1. Evidencia sobre los modelos

### Qué pude reconstruir

Leí los tres archivos de `research/results/` y recalculé los promedios de Top-1, pérdida logarítmica y Brier a partir de los ensayos individuales. Coincidieron con los resúmenes. En cada manifiesto también coincidieron los 14 hashes de código al normalizar los finales de línea de Windows a LF. Eso verifica los archivos declarados y la agregación. El entrenamiento original no se volvió a ejecutar.

| Campaña | Ensayos registrados | Giros de prueba por ensayo | Uso |
|---|---:|---:|---|
| `core-20260912.json` | 160 | 1.000 | Ocho escenarios, 20 repeticiones cada uno |
| `recalibration-20260912.json` | 40 | 300 | Recalibración fuera de línea y en línea |
| `representation-20260912.json` | 15 | 300 | LSTM one-hot, LSTM ordinal y ExtraTrees |

Hay **215 registros y 200 hashes de datos distintos**. Las 15 secuencias de representación también están en recalibración. Además, las 40 combinaciones de escenario y semilla de recalibración aparecen en la campaña principal con otro horizonte. Es útil para emparejar métodos. Contar todos los registros como réplicas independientes inflaría la cantidad de evidencia.

### Control nuevo sobre las mismas 15 secuencias

Regeneré las 15 secuencias de representación y verifiqué cada `dataset_sha256`. En cada una usé los 600 giros iniciales para contar cuántas de las 599 transiciones repetían el número anterior. Estimé la probabilidad de repetición con `p = (repeticiones + 1) / 601`. Durante los 300 giros siguientes asigné `p` al número anterior y `(1 − p) / 36` a cada otro número. El parámetro quedó fijo. El número anterior avanzó después de observar cada resultado.

La tabla muestra **pérdida logarítmica media**. Un valor menor indica mejor asignación de probabilidad a los resultados observados. Cada columna usa cinco secuencias de 300 giros de prueba. La última fila es el control que calculé durante esta revisión.

| Método | Uniforme | Sesgo fijo | Dependencia |
|---|---:|---:|---:|
| Uniforme teórico | 3,6109 | 3,6109 | 3,6109 |
| Frecuencia suavizada | 3,6323 | **3,5028** | 3,6405 |
| ExtraTrees | 3,8310 | 3,7158 | 3,8925 |
| LSTM one-hot | 3,6164 | 3,5064 | 3,6591 |
| LSTM ordinal | 3,6185 | 3,5056 | 3,6530 |
| Repetición estimada | 3,6103 | 3,6089 | **3,0686** |

En `dependence`, el generador asigna al último número una probabilidad de `0,30 + 0,70/37`, aproximadamente 31,89 % (`src/utils/research_benchmark.py`, líneas 100–105). El control aprendió probabilidades de entre 31,11 % y 35,77 % en los prefijos. Acertó **478/1.500** resultados como primera opción. ExtraTrees acertó 92, LSTM one-hot 49, LSTM ordinal 47 y la distribución uniforme con desempate fijo 43. La pérdida del control fue inferior a la uniforme en las cinco secuencias de dependencia.

El control fue elegido después de leer el generador y está diseñado para esa señal. Sirve para comprobar que un patrón deliberado se puede recuperar sin mirar el futuro. Una diferencia mínima en el escenario uniforme, como 3,6103 frente a 3,6109, es insuficiente para sostener una ventaja. Las LSTM de esta campaña usaron tres épocas y 32 unidades ocultas. Los datos tampoco permiten generalizar a toda arquitectura recurrente ni a otra configuración.

**Próximo experimento.** Congelar de antemano los controles uniforme, frecuencia, repetición y una matriz de transición suavizada. Generar nuevas semillas y variar la fuerza de repetición, incluida cero. Medir pérdida y Brier por secuencia, diferencias emparejadas, cobertura y costo. Agregar una prueba de sobreajuste sobre una secuencia determinista corta para separar errores de representación, alineación de etiquetas y optimización. Recién después compararía más épocas o mayor capacidad.

### Qué conservar y qué dejar experimental

- **Recalibración.** En el escenario de exceso de confianza, la temperatura redujo la pérdida media de 3,5730 a 2,5822. La variante en línea la subió a 15,4287 y quedó por encima de la base en los ocho escenarios. Inspeccionaría la masa asignada a la clase observada y cuántos giros llegan al piso de probabilidad de `1e-12` antes de habilitarla por defecto.
- **Detección.** En la campaña principal el monitor multinomial registró 0/20 alarmas en uniforme, 20/20 en cambio abrupto y 10/20 en cambio gradual. Una de las diez alarmas graduales llegó antes del cambio. Para medir detección posterior corresponden 9/20. Conviene mostrar ambas tasas en la salida resumida, que hoy destaca las alarmas totales.
- **Políticas.** Verifiqué las 47 acciones contra los 37 resultados posibles con una unidad. Para cada acción con apuesta, la suma de ganancias netas sobre los 37 resultados fue −1. Para PASS fue 0. Bajo uniformidad independiente, el valor esperado por unidad apostada es −1/37. Reportaría beneficio por giro frente a PASS, exposición, caída máxima de saldo y ROI por separado. Ganarle a un agente que apuesta al azar puede significar simplemente apostar menos.

## 2. Integridad de los datos y operación

### 2.1. La exportación puede reemplazar la base activa · Crítico

**Reproducido con SQLite descartable.** En `roulette_cli.py`, líneas 603–625, `export_data` carga los números, abre el destino en modo escritura y devuelve éxito. Si el destino apunta a la base de origen, la cabecera `SQLite format 3` queda reemplazada por `number` y las filas del CSV. El resto de las tablas se pierde. En las líneas 1045–1050, `evaluate` también escribe el JSON antes de devolver el código de salida por falta de ventanas y acepta la ruta de la base o del modelo.

Compartir la protección que ya existe en `monitor` (líneas 959–964). Resolver rutas y comprobar identidad de archivos existentes con `samefile`, incluyendo enlaces, antes de abrir el destino. Proteger base, archivos auxiliares activos, modelo y estado. Escribir a un temporal en el directorio de destino y publicar con reemplazo atómico. La escritura atómica por sí sola también puede reemplazar el archivo equivocado.

**Prueba de regresión.** Usar una base temporal y un modelo de prueba. Intentar exportar sobre cada entrada y sobre un alias de ruta. Verificar error, hash intacto y reapertura exitosa. Simular también una falla a mitad de una salida válida.

### 2.2. El orden usado para predecir puede diferir del orden almacenado · Alto

**Reproducido.** `src/database/models.py`, líneas 446–476 y 569–582, liquida contra el número de filas que había antes de insertar, pero lee el historial por fecha e ID. Guardé un 25 a las 16:01, emití una predicción de 7 y luego ingresé un 7 con hora 16:00. La consulta devolvió `[7, 25]` y el registro marcó **100 % de acierto** sobre un resultado cronológicamente anterior.

**Segundo caso, con dos escritores.** La versión se comprueba al emitir la predicción (líneas 485–495). Mientras la CLI esperaba un resultado, otra conexión agregó un 0. La CLI aceptó después un 7, mostró aciertos contra ese 7 y detectó la discrepancia recién en la emisión siguiente. SQLite ya había liquidado la predicción contra el 0. La GUI también guarda primero y verifica al volver a predecir (`roulette_cli.py`, líneas 234–287, y `src/gui/app.py`, líneas 249–292).

**Corrección.** En la misma transacción `BEGIN IMMEDIATE`, resolver reintentos por ID, validar la versión que recibió el cliente, verificar el orden del evento, insertar y devolver las predicciones efectivamente liquidadas. Si la versión cambió, recargar antes de registrar otro resultado. Las correcciones históricas necesitan un flujo separado que invalide los pronósticos afectados. Probar fechas iguales, fechas anteriores, dos escritores y reintentos del mismo evento.

### 2.3. Captura con giros intermedios y reconexión · Alto

**Reproducido con lecturas OCR simuladas.** Con historial aceptado `[3, 7]`, pantalla de más reciente a más antiguo `[11, 8, 7, 3]` y lectura principal 11, el monitor guarda el 11 antes de reconciliar. La secuencia local pasa a `[3, 7, 11]`, la reconciliación queda pendiente y el 8 falta en los giros aceptados. Otra notificación de la misma imagen puede crear un segundo 11 porque cada observación recibe un UUID nuevo. La deduplicación por ID protege el reintento del mismo objeto, pero dos lecturas pueden generar objetos distintos.

Ver `src/capture/roulette_monitor.py`, líneas 167–186 y 336–353, y `src/capture/reconciliation.py`, líneas 8–29. Cuando existe historial visible, reconciliar contra la versión previa y confirmar el lote ordenado `[8, 11]` en una única transacción. Si hay más de una alineación posible, conservar el lote pendiente. Un segundo evento con el mismo número puede ser legítimo. La prueba debe cubrir tanto una pantalla idéntica como dos giros consecutivos iguales.

**Riesgo adicional por inspección.** `data/capture_config.json` trae coordenadas concretas y 60 segundos de inactividad. El monitor habilita la reconexión al crearse y, si está configurada y PyAutoGUI está disponible, hace clic en una coordenada sin comprobar qué ventana ocupa ese lugar (líneas 84, 207–208 y 358–397). Dejarla desactivada por defecto, versionar solo una plantilla sin coordenadas y verificar ventana y botón antes de actuar. No se ejecutaron clics reales.

### 2.4. El CSV y los nombres de sesión pueden mezclar historiales · Alto

**Reproducido.** Un CSV con encabezado `spin_id,number` y filas `1,12`, `2,37` y `3,0` se importó exitosamente como `[1, 12, 2, 3, 0]`. Los identificadores se volvieron giros y el 37 desapareció sin aviso. La CLI y el repositorio mantienen dos lectores independientes. Además, la exportación de todas las sesiones escribe solo la columna `number`, de modo que reimportarla borra los límites entre sesiones.

- Centralizar la lectura de `roulette_cli.py`, líneas 492–539, y `src/database/repository.py`, líneas 96–119. Con encabezado usar una columna inequívoca. Conservar las listas de números sin encabezado como formato explícito. Informar fila y valor inválido antes de crear la sesión.
- Para exportación múltiple incluir identificador de sesión, secuencia, hora, origen y resultado. Verificar que un ciclo de exportación e importación preserve el orden y los límites.
- La base admite nombres iguales. La GUI elige el primer nombre coincidente y confirma el borrado por nombre. En una prueba con dos sesiones homónimas ambas selecciones resolvieron al mismo ID. Mostrar nombre e ID, operar por ID y rechazar búsquedas ambiguas en `add`. Ver `src/gui/components.py`, líneas 33–40, `src/gui/app.py`, líneas 177–183 y 219–231, y `roulette_cli.py`, líneas 469–485.

### 2.5. El registro de predicciones difiere de lo que ve el usuario · Alto

**Reproducido con CLI y una base SQLite temporal.** Tras 200 sietes y otro 7, se muestran cinco pronósticos activos, de los que cuatro aciertan. La base registra cuatro aciertos sobre cuatro. Al activarse `bias`, el consenso deja de ser `fair` y el bucle de persistencia sigue excluyendo `fair`. El test actual usa un historial menor al umbral.

Hay otro efecto. `bias.predict_proba` devuelve frecuencias suavizadas, igual que `rolling_frequency`. Con un solo predictor activo, `consensus` también devuelve esa distribución. En la prueba las tres etiquetas asignaron al 7 la misma probabilidad de 201/237. La precisión global de la CLI cuenta filas y le da tres votos al mismo estimador. Esto puede mejorar o empeorar el porcentaje según el resultado.

**Corrección.** Construir una colección única que alimente pantalla, persistencia y evaluación. Conservar el nombre del método, marcar alias y distinguir cantidad de giros de cantidad de pronósticos. Mostrar precisión por método y cobertura sobre giros compartidos. Probar historiales de 199, 200 y 201 giros, con resultados 0 y 7, verificando vectores, nombres e identificadores.

**Código.** `roulette_cli.py`, líneas 234–245 y 310–326. `src/engine/prediction_engine.py`, líneas 192–236. `src/utils/bias_aware_predictor.py`, líneas 131–132. `src/utils/evaluation_harness.py`, líneas 953–959. `src/database/models.py`, líneas 686–718.

## 3. Entrenamiento y evaluación de agentes

### 3.1. Se reutilizan las semillas de entrenamiento · Alto

**Por inspección de los valores predeterminados.** Cada episodio reinicia el generador del entorno con la semilla base más el índice. El simulador uniforme consume la misma inicialización y los mismos 20 giros de contexto. Los resultados coinciden mientras ambos episodios sigan activos, aunque las políticas tomen decisiones distintas y terminen en momentos diferentes.

| Agente | Semillas de entrenamiento | Semillas de prueba | Coincidencias |
|---|---|---|---:|
| DQN | 42 a 541 | 42 a 141 | 100/100 |
| Hiperheurístico (HH) | 43 a 1.042 | 43 a 142 | 100/100 |

Esto impide interpretar la comparación como generalización a simulaciones nuevas. No demuestra que el agente haya memorizado los giros. Las campañas JSON de predictores usan un circuito distinto.

**Corrección.** Derivar generadores independientes por fase, episodio y finalidad con `SeedSequence`. Separar la aleatoriedad del entorno de la exploración del agente. Dentro de prueba, reutilizar exactamente la misma secuencia de resultados entre candidatos. Guardar la fase, las semillas y las huellas de cada secuencia. Verificar que reanudar no repita episodios.

**Código.** `train.py`, líneas 201–206, 389–393 y 515. `test.py`, líneas 138–141, 362–366 y 423. `train_hh.py`, líneas 308–311. `test_hh.py`, líneas 191–192. `compare_agents.py`, líneas 241–246. `src/environment/roulette_env.py`, líneas 250–251 y 297–321.

### 3.2. El comparador aleatorio usa simulación y el DQN puede omitir la reserva · Alto

En `test.py`, líneas 261–284, `test_random_agent` obtiene `held_out_segments` y usa solo la cantidad de segmentos. Nunca llama a `env.set_real_data` y hace `env.reset()` sin usar la semilla recibida. La rama DQN sí carga cada segmento, líneas 138–141. El comando `--use-real-data --compare-random` termina informando una mejora entre fuentes diferentes, líneas 460–491.

Además, hay un episodio por sesión. El episodio termina por saldo, objetivo o límite de pasos. La cola de esa sesión queda sin recorrer. Comprobé los tamaños con las funciones reales de `src/datasets.py`. Las siguientes son cotas de cobertura por el límite predeterminado de 100 pasos, antes de posibles terminaciones anticipadas.

| Giros de la sesión | Reservados para prueba | Máximo evaluable | Cobertura máxima |
|---:|---:|---:|---:|
| 500 | 100 | 100 | 100 % |
| 501 | 101 | 100 | 99,01 % |
| 1.000 | 200 | 100 | 50 % |
| 5.000 | 1.000 | 100 | 10 % |

**Corrección.** Una sola rutina debe entregar a todas las políticas el mismo contexto y los mismos pares de ID y resultado. Definir de antemano si, al terminar, una política continúa con PASS o si se cierra el episodio y se informa cobertura parcial. No reiniciar el saldo de forma implícita. Si se exige evaluar toda la reserva, seguir registrando los resultados hasta el último ID.

**Prueba que falta.** `test_training_partition.py`, líneas 22–33, usa 15 giros reservados con un límite de 15 y solo comprueba los episodios del comparador. Agregar 1.000 giros, salida anticipada y dos sesiones. Comparar los ID y resultados visitados, su orden, unicidad, cobertura y origen.

### 3.3. Un checkpoint puede pasar la verificación con el orden cambiado · Alto

**Reproducción aislada con metadatos de prueba.** La función `_check_policy_partition` de `src/utils/evaluation_harness.py`, líneas 412–433, convierte las observaciones originales en un diccionario y comprueba la intersección de identificadores. Se pierde el orden. Para un entrenamiento con ID 0–79 de una sesión de 100, reordené la entrada a `[0…19, 80…99, 20…79]`. La función aceptó la ventana de posiciones 20–29, aunque 60 giros utilizados al entrenar quedaron después de esa ventana. `held_out_segments` rechazó esa misma entrada.

Compartir un validador ordenado por sesión entre ambos flujos. Exigir coincidencia del origen, secuencia de pares ID y número, frontera y particiones. Si se quieren aceptar nuevos giros posteriores, documentar una regla de extensión que preserve íntegro el prefijo original. Incluir el hash del checkpoint en el manifiesto para poder reconocer el modelo aunque cambie el archivo bajo la misma ruta.

### 3.4. El HH aprende en otra fila de la tabla Q · Alto

**Reproducido con el agente tabular real.** `select_llh` calcula el estado usando el rendimiento de la estrategia anterior y elige la siguiente. `select_action` vuelve a calcular el estado, ahora con la estrategia nueva. `update` usa esa segunda clave. El mismo estado sobrescrito llega al almacenamiento de experiencias del HH neuronal según la lectura del código.

Con semilla 1, tasa de aprendizaje 1, descuento 0, estrategia previa MARTINGALE con una recompensa de +35 y FLAT_BETTING sin usos, forcé la elección de FLAT con un valor Q de 3. La acción fue 3, el resultado fue 4 y la recompensa terminal fue −1.

| Clave del estado para FLAT | Q inicial | Q esperada | Q observada |
|---|---:|---:|---:|
| `(1, 0, 0, 2, 0)` usada al elegir | 3 | −1 | 3 |
| `(1, 0, 0, 0, 0)` recalculada después | 0 | 0 | −1 |

Guardar una decisión inmutable con estado, estrategia, acción e importe hasta recibir la recompensa. Definir también un único responsable de seleccionar estrategia. Entrenamiento y prueba la seleccionan por giro y `update` puede volver a seleccionarla tras cinco pasos o tres pérdidas. `compare_agents.py` delega el cambio al agente. Así se comparan cadencias distintas.

Ver `src/agents/hyper_heuristic.py`, líneas 402–444, 503–528 y 734–768. `train_hh.py`, línea 121. `test_hh.py`, línea 56. `compare_agents.py`, líneas 81–83.

### 3.5. Reanudación y decisiones en vivo · Medio

- `train.py`, líneas 130–132 y 189–198, comprueba entorno y partición, pero omite el tipo de controlador. Un checkpoint fuzzy se guarda dentro del DQN y deja el decaimiento de exploración en 1. Reanudarlo como DQN simple puede dejar la exploración fija. Además, las líneas 304–318 publican parámetros de la invocación aunque `DQNAgent.load` haya restaurado otros. Validar el tipo y exportar la configuración efectiva. Ver `src/agents/dqn_agent.py`, líneas 468–481, y `src/agents/fuzzy_adaptive.py`, líneas 733–735 y 804–825.
- En la CLI y GUI, `get_policy_decision()` recibe valores predeterminados de saldo 1.000, saldo inicial 1.000 y apuesta 1. El cociente observado por el DQN queda en 1. Si la intención es mostrar un escenario hipotético, etiquetarlo con esos valores. Para seguimiento real, persistir el saldo y el importe por sesión. Ver `src/engine/prediction_engine.py`, líneas 238–264, `roulette_cli.py`, línea 241, y `src/gui/app.py`, línea 293.

## 4. Diagnósticos e inferencia

### 4.1. El umbral de sesgo de `metrics` falla con muestras chicas · Alto

La CLI admite 50 giros. `format_distribution_report` afirma “significant bias detected” cuando la divergencia Jensen–Shannon (JSD) llega a 0,05. Ese umbral fijo no incorpora el tamaño muestral. Ver `roulette_cli.py`, líneas 824–841, y `src/utils/metrics.py`, líneas 51–71, 253–285 y 386–396.

**Simulación independiente.** Reproduje la fórmula con NumPy, recorte mínimo de `1e-10`, normalización y logaritmo natural. Generé 10.000 secuencias uniformes por tamaño, reiniciando `random.Random(42)` y usando `randrange(37)`. La última columna indica cuántas secuencias tendrían al menos un número marcado por el criterio individual de dos desviaciones. La simulación evalúa esas reglas concretas. No mide el error del monitor secuencial ni el de los tests de `randomness`.

| Giros | Mediana de JSD | JSD ≥ 0,05 | Algún número fuera de ±2 σ |
|---:|---:|---:|---:|
| 50 | 0,12349 | 9.996/10.000 | 8.823/10.000 |
| 100 | 0,05475 | 6.315/10.000 | 9.212/10.000 |
| 200 | 0,02397 | 5/10.000 | 8.828/10.000 |
| 500 | 0,00911 | 0/10.000 | 8.562/10.000 |

A 50 giros, el mensaje de sesgo se activaría el **99,96 %** de las veces bajo el propio modelo uniforme del proyecto. El mismo umbral cambia de comportamiento drásticamente con el tamaño de muestra.

**Corrección.** Mantener la divergencia como descripción de distancia. Para una muestra prefijada, reutilizar `uniformity_test` en `src/utils/randomization.py`, que ya implementa Monte Carlo multinomial para conteos escasos. Para números individuales aplicar pruebas binomiales y corrección por multiplicidad. Para inspección repetida utilizar el monitor persistente con la familia definida antes de observar los resultados.

### 4.2. El script de patrones imprime conclusiones fijas · Alto

`analyze_patterns.py`, líneas 199–232, imprime un estadístico χ² de 18,63, una conclusión de rueda justa, porcentajes, los números 5, 9, 1 y 15 y referencias a 169 giros independientemente de la entrada. Con 200 resultados iguales a 7 se mantuvo ese texto. El estadístico calculado sobre esos conteos es 7.200. También se calcula la ausencia de un número en 20 giros como 17/37, aunque pueden repetirse valores. Bajo independencia uniforme corresponde `(36/37)^20`, aproximadamente 57,81 %.

Eliminar las conclusiones escritas a mano o moverlas a un ejemplo histórico identificado. Generar títulos, cifras y texto desde el mismo resultado estructurado. Separar las sesiones en los cálculos de rachas y transiciones de `analyze_patterns.py` y `analyze_data.py`. Una prueba con dos conjuntos opuestos debe cambiar tanto las métricas como la interpretación.

### 4.3. Casos particulares que distorsionan la incertidumbre · Medio

| Función | Hallazgo y evidencia | Corrección propuesta |
|---|---|---|
| `neighbor_clustering_test` en `src/utils/bias_detection.py`, líneas 398–422 | Incluye la distancia cero y calcula la probabilidad como si las repeticiones estuvieran excluidas. A distancia 3 hay 7 de 37 resultados cercanos, frente al 6/36 usado | Para distancias enteras de 0 a 18 usar `(2d + 1)/37`. Verificar enumerando los 1.369 pares ordenados |
| `_runs_test` en `src/utils/randomness.py`, líneas 147–165 | Con 49 etiquetas iguales y una distinta en un extremo, la aproximación normal da un valor p de aproximadamente 0,000001. Solo dos de las 50 posiciones dan una desviación absoluta tan extrema, con probabilidad exacta 0,04 | Usar distribución exacta o permutaciones para grupos escasos. Incluir los rechazos ajustados de rachas en la advertencia de dependencia de las líneas 76–85 |
| `block_bootstrap_indices` en `src/utils/temporal_statistics.py`, líneas 32–71 | Con índices observados `[0, 2, 3, …, 10]`, una sola ejecución, semilla 42 y 10.000 remuestreos, el giro aislado recibió 4,037 % del peso frente al 10 % original. Se elige tramo proporcionalmente al largo y luego se extraen menos índices de los tramos cortos | Para cobertura irregular, remuestrear dentro de cada tramo preservando su tamaño o corregir los pesos por longitud efectiva del bloque. Probar huecos y tramos desiguales. El ejemplo no afecta al caso de una secuencia completa y contigua |

## 5. Rendimiento, herramientas y mantenimiento

**Importaciones.** Medí una carga por tamaño en una base SQLite temporal. Crear una sesión de 4.000 giros tardó 0,147 s, una de 8.000 tardó 0,500 s y otra de 16.000 tardó 2,433 s. Son tiempos locales orientativos. En una sesión recién creada, `src/database/repository.py`, líneas 86–92, llama por giro a `_insert_spin`, que vuelve a contar filas y busca predicciones pendientes. Para una sesión nueva, validar antes, insertar con `executemany` en una sola transacción y preservar la secuencia. Mantener la liquidación normal al anexar a una sesión existente. Medir también un índice de lectura por `(session_id, timestamp, id)` y otro parcial para predicciones pendientes.

**Entrenamiento HH con detección activada.** `--bias-window 200` funciona como tamaño mínimo. No limita el historial. `src/utils/bias_detection.py`, líneas 612–628 y 670–676, vuelve a generar informes completos en cada giro a partir del 200. `train_hh.py`, líneas 135–143 y 271–282, consulta la señal cada 50 giros. Si se completaran 1.000 episodios de 500 pasos, serían hasta 499.801 informes. Es una cota calculada, no una medición de entrenamiento. Usar el monitor incremental con `descriptive_reports=False`, comprobar el mínimo de observaciones sin depender de `get_report()` y actualizar la validación de reanudación.

**Otros errores reproducibles.**

| Ubicación | Disparador y efecto | Prueba esperada |
|---|---|---|
| `src/utils/backtesting.py`, líneas 77 y 388–401 | Con `[0]*100 + [1]*100`, estrategia de cinco números frecuentes, ventanas 100/50 y saldo 1, el segundo período divide por cero | Conservar la pérdida del primero y reportar agotamiento o PASS. El rendimiento porcentual sobre saldo cero queda indefinido |
| `scripts/dump_db.py`, líneas 39–45 | El SQL regenerado conserva BEGIN, omite COMMIT y deja `user_version=0`. La apertura normal exige versión 2 para una base que ya tiene tablas | Generar, restaurar, cerrar, reabrir con `Database` y comprobar versión e integridad. El archivo SQL actualmente versionado sí incluye la versión |
| `src/database/repository.py`, líneas 360–378 | `get_summary()` trata los diccionarios de `get_all_sessions()` como objetos. Una sesión alcanza para obtener `AttributeError` | Probar con 0, 1 y 2 sesiones. Unificar el tipo de retorno |
| `roulette_cli.py`, líneas 561–568 | `stats` consulta `total_spins` cuando `full_analysis` devuelve solo `error` por tener entre 1 y 9 giros | Respuesta descriptiva sin excepción para 0, 1, 9 y 10 giros |
| `roulette_cli.py`, líneas 852–887 | `heatmaps --include-drift` retorna después de recorrer sesiones. Las llamadas por sesión ya no pueden entrar en la rama global | Generar una única comparación entre sesiones y un mapa individual por sesión |
| `src/gui/app.py`, líneas 453–474, y `src/utils/heatmaps.py`, línea 685 | El trabajo cancelado puede escribir gráficos definitivos antes de verificar si la sesión sigue vigente | Renderizar en un directorio temporal y publicar al validar la versión. Limpiar también los últimos números al pasar a una sesión vacía en `src/gui/components.py`, líneas 161–164 |

## 6. Plan de trabajo verificable

Implementaría los cambios en entregas chicas. Evitaría una reescritura general mientras se corrigen los resultados de referencia.

1. **Proteger archivos y captura.** Centralizar el control de destinos, desactivar clics por defecto y verificar restauración del esquema. Probar siempre sobre archivos descartables.
2. **Definir una operación de registro por sesión.** Compartir entre CLI, GUI y OCR la escritura condicionada a la versión, la deduplicación y la liquidación. Una colección de pronósticos debe alimentar a la vez lo mostrado y lo registrado. Conservar los límites de sesión en el CSV.
3. **Unificar el recorrido de evaluación.** Compartir el contrato de partición y la generación de episodios entre DQN, HH y comparadores. Exportar conjunto previsto, conjunto observado, motivos de exclusión y huella del modelo. Corregir la transición de HH antes de volver a entrenarlo.
4. **Hacer verificables las conclusiones estadísticas.** Eliminar los textos fijos, separar medidas descriptivas de inferencia y automatizar controles con muestras uniformes, dependencia deliberada y sesgo fijo. Exigir que cada prueba indique qué hipótesis evalúa.
5. **Repetir las campañas con semillas reservadas.** Medir pronósticos y decisiones por separado. Publicar dispersión por ensayo, diferencias emparejadas y casos en que un método falló o quedó sin datos. Medir duración y memoria antes de ampliar el modelo.

**Automatización sugerida.** Ejecutar en cada cambio el perfil `core` con Python 3.12 y las dependencias fijadas. Agregar una ejecución CPU para los agentes, guardado y reanudación, y una verificación separada para captura e interfaz. El perfil core enumera manualmente los módulos y deja afuera, por ejemplo, `test_temporal_bootstrap.py`, que sí funcionó con NumPy. Hay una regla que ignora `.github/` en `.gitignore`. Si se usa GitHub Actions, revisar esa regla para que los flujos queden versionados. Mantener pruebas, scripts interactivos y comandos de evaluación en directorios distinguibles.

## 7. Alcance y reproducción

- **Código.** Los 96 archivos Python versionados compilaron en memoria con Python 3.12.14. Identifiqué 163 métodos de prueba por análisis del código. Ese conteo no equivale a pruebas ejecutadas. No modifiqué la aplicación, los datos ni los modelos.
- **Ejecución.** El intérprete predeterminado era Python 3.14.6. Encontré otro Python 3.12.14 con NumPy 2.3.5, distinto de la versión 2.2.6 fijada. Intenté ambos perfiles de `scripts/run_checks.py`. Faltaron SciPy, Gymnasium, Matplotlib y, para el perfil completo, PyTorch, MSS y CustomTkinter, entre otras dependencias. El entorno no pudo resolver el dominio de PyPI. Esos errores de importación no demuestran fallos funcionales.
- **Pruebas oficiales que sí pasaron.** Dos pruebas de corrección por comparaciones múltiples, una de ayuda de CLI con codificación de Windows y una del bootstrap temporal. También ejecuté verificaciones puntuales de SQLite, liquidación, particiones, HH tabular, backtesting, remuestreo y campañas.
- **Aislamiento.** Las pruebas de escritura usaron bases y archivos temporales. Para probar rutas de interfaz se sustituyeron widgets y dependencias de importación ausentes. En captura se inyectaron lecturas OCR. Para probar el control de procedencia se aisló la función con una política de prueba. No se verificaron una captura en vivo, una ventana gráfica real, la ejecución CUDA ni el reentrenamiento de redes.

### Reproducción del control de repetición y de las alertas

Estos dos ejemplos son independientes. Se ejecutan desde la raíz del repositorio con Python y NumPy. El primero reconstruye solo el escenario de dependencia y verifica los hashes antes de calcular las métricas. El índice 4 corresponde a la posición de `dependence` en la lista `SCENARIOS` de la revisión analizada.

```python
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

report = json.loads(Path("research/results/representation-20260912.json").read_text())
cfg = report["config"]
k = cfg["reference_size"] + cfg["calibration_size"]
n = k + cfg["observations"]
losses, hits = [], 0
for row in report["trials"]:
    if row["scenario"] != "dependence":
        continue
    seed = np.random.SeedSequence([cfg["seed"], 4, row["trial"]])
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype="<i8")
    truth = np.full((n, 37), 1 / 37, dtype="<f8")
    base = truth.copy()
    for i in range(n):
        if i:
            truth[i] = 0.7 / 37
            truth[i, y[i - 1]] += 0.3
        y[i] = rng.choice(37, p=truth[i])
    fingerprint = sha256(y.tobytes() + truth.tobytes() + base.tobytes()).hexdigest()
    assert fingerprint == row["dataset_sha256"]
    p = (1 + np.sum(y[1:k] == y[:k - 1])) / (k + 1)
    assert p > 1 / 37
    same = y[k:] == y[k - 1:-1]
    hits += int(same.sum())
    losses.append(-np.log(np.where(same, p, (1 - p) / 36)).mean())
print(len(losses), hits, round(float(np.mean(losses)), 6))
# 5 478 3.068554
```

La segunda reproducción calcula directamente la divergencia empleada por el informe de `metrics` y cuenta las veces que activa la etiqueta de sesgo bajo uniformidad.

```python
import random

import numpy as np

for n in (50, 100, 200, 500):
    rng = random.Random(42)
    counts = np.array([
        np.bincount([rng.randrange(37) for _ in range(n)], minlength=37)
        for _ in range(10_000)
    ])
    p = np.clip(counts / n, 1e-10, 1)
    p /= p.sum(axis=1, keepdims=True)
    q = 1 / 37
    mid = (p + q) / 2
    jsd = 0.5 * (p * np.log(p / mid) + q * np.log(q / mid)).sum(axis=1)
    print(n, int(np.sum(jsd >= 0.05)))
# 50 9996
# 100 6315
# 200 5
# 500 0
```
