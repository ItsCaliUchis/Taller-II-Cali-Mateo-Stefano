# Optimización, caché y concurrencia

El proyecto usa optimización en dos niveles: durante el entrenamiento y durante la atención de inferencias en Mallow. `schedule` coordina comandos del pipeline; el worker de Mallow coordina solicitudes interactivas. Son mecanismos separados.

## Planificador del pipeline (`schedule`)

El plan por defecto se guarda en `optimization_results/plan.json`. Cada entrada identifica un comando y sus argumentos. El planificador valida las salidas declaradas en `src/commands.info.json`, registra el estado en `optimization_results/pipeline_state.json` y escribe logs por etapa bajo `optimization_results/pipeline_logs/`.

```powershell
poetry run schedule plan
poetry run schedule start --workers 2
poetry run schedule run --overwrite
poetry run schedule status
poetry run schedule gui
poetry run schedule stop
```

- `start` inicia el plan en segundo plano; `run` lo mantiene en primer plano.
- `--workers N` permite concurrencia entre comandos contiguos que comparten `parallel_group`. Las etapas sin grupo van solas; las dependencias introducen una barrera.
- `--overwrite` pide regenerar salidas existentes. Si hay salidas parciales o inválidas, la etapa se bloquea sin esta opción.
- `--skip-contextual` omite BERT y ELMo; `--full-evaluation` amplía las curvas SGD; `--sgd-jobs N` regula concurrencia interna de sus curvas.
- `status`, `stop`, `gui` y `plan` permiten inspeccionar o administrar la ejecución.
- Una ejecución nueva inicia estado/logs limpios de `schedule`; conserva datos, matrices, modelos y checkpoints del pipeline.
- `--no-notify` desactiva la notificación de Windows al terminar.

El catálogo define dependencias, grupo, salidas, argumentos por defecto y reglas de overwrite. El plan puede editarse desde la GUI o como JSON. La concurrencia de `schedule` consume CPU y RAM junto con cualquier aplicación abierta; usar más workers puede aumentar el rendimiento y también la presión de memoria.

## Optimización de SGD

SGD calcula curvas de aprendizaje para distintas representaciones. La configuración estándar usa 3 folds × 3 tamaños; `--full-evaluation` usa 5 × 5 y tarda más. Por defecto se usa un proceso para las curvas; `--jobs N` habilita paralelismo de scikit-learn. Los resultados por representación se guardan en checkpoints bajo `optimization_results/sgd_checkpoints/` para reanudar tras una interrupción compatible.

## Optimización de RNA

RNA procesa BoW, TF-IDF mono/bigrama y FastText en minibatches. Por defecto el batch es 2048 filas y el dispositivo es `auto` (CUDA si PyTorch la expone; CPU en otro caso). Las matrices dispersas se conservan dispersas al calcular la primera capa cuando es posible. Si pasan el umbral de características, se aplica selección chi-cuadrado ajustada sobre el conjunto de entrenamiento y se reutiliza para validación y test.

Optuna busca hiperparámetros maximizando F1 macro y aplica `MedianPruner`. Los estudios SQLite quedan en `optimization_results/rna_results/optuna/`. Los checkpoints reanudables quedan en `optimization_results/rna_checkpoints/`; los pesos, scalers y metadatos finales se guardan en `models/rna/`. Cachés de selección de características se guardan en `optimization_results/training_cache/`. `--overwrite` permite regenerar resultados y reutilizar checkpoints compatibles; `--restart` reinicia desde cero.

## Mallow: carga, cachés y cola de trabajos

Mallow y el motor viven en un solo proceso. Para que una carga de modelo no ocupe el hilo que responde a la interfaz, el motor usa un `ThreadPoolExecutor` global de un worker. Inferencias individuales y análisis CSV se colocan en esa cola, se informa el estado (en cola, etapa actual, terminado o fallido) y Mallow consulta el progreso periódicamente. El worker procesa una tarea a la vez; solicitudes siguientes esperan. Gradio permite hasta 16 eventos de interfaz concurrentes, pero las inferencias del motor no corren en paralelo.

El motor aplica tres niveles de reutilización durante la sesión:

1. **Caché de modelos:** estimadores cargados desde `.pkl`/`.joblib` y pesos RNA quedan en memoria por ID de artefacto.
2. **Caché de vectorizadores en memoria:** evita volver a cargar o reconstruir el vectorizador para cada reseña.
3. **Caché serializada en disco:** los vectorizadores reconstruidos se guardan bajo `vectorizadores/inference_<representación>_<dimensión>.pkl` y se reutilizan en siguientes inicios si coinciden con la dimensión requerida.

Las cachés en memoria viven hasta que termina el proceso y no tienen política de expulsión ni límite configurable; cargar muchos modelos puede aumentar la RAM. El panel Motores muestra disponibilidad, carga en memoria o error. La carga ocurre bajo demanda en la primera inferencia.

Cada CSV se procesa secuencialmente a través del mismo motor. La implementación carga las filas y acumula las predicciones antes de escribir el resultado temporal; por eso lotes grandes usan memoria proporcional al tamaño de entrada/salida y tardan más. El CSV descargable conserva columnas originales y agrega sentimiento y probabilidades negativa, neutral y positiva. Admite encabezados `text`, `review`, `reviews`, `review_text` o `content`; en su defecto usa la primera columna, y omite filas vacías.

## Diagnóstico y logs

`logs/mallow.log` es un log rotativo: 5 MB por archivo y tres rotaciones. Registra identificador de trabajo, carga de modelo/vectorizador, transformación, predicción, duración, esperas periódicas para operaciones largas y excepciones. El worker actualiza la etapa en curso para que Mallow muestre progreso. Estos logs son locales e ignorados por Git.

Las decisiones de dispositivo CUDA/RAM para entrenamiento y la concurrencia de `schedule` afectan el uso de recursos. La cola serial del motor protege la interfaz de cargas simultáneas duplicadas, pero no vuelve rápidas las inferencias o los CSV grandes ni reduce el tamaño de los modelos retenidos en memoria.
