# Referencia de funciones y rutas compartidas

Esta referencia resume los puntos que conectan varios módulos. El catálogo de CLI está en `src/commands.info.json`; las rutas compartidas están en `src/config.py`. Los helpers internos no son necesariamente contratos estables fuera del repositorio.

## Configuración y rutas (`src/config.py`)

`PROJECT_ROOT` se resuelve desde la ubicación del módulo y, como alternativas, `TALLER_PROJECT_ROOT` o el directorio actual del repositorio. Al importar la configuración se crean las carpetas base de datos, reportes, resultados de optimización, modelos y vectorizadores.

| Constante / grupo | Contenido |
|---|---|
| `DATA`, `dataset_raw`, `dataset_clean` | Entrada raw y dataset limpio bajo `data/`. |
| `bow_vect`, `bow_vocab`, `idf_monogram`, `idf_bigram`, `fasttext_embeddings`, `bert_vect`, `elmo_vect` | Matrices y vocabularios del preprocesamiento. |
| `bow_vectorizer`, `tfidf_monogram_vectorizer`, `tfidf_bigram_vectorizer`, `fasttext_vectorizer` | Serializados de inferencia en `vectorizadores/`. |
| `MODELS`, `RNA_MODELS`, `SVM_MODELS`, `LINEAR_SVC_MODELS`, `models_sgd`, `sgd_balanced`, `sgd_nbalanced` | Destinos de modelos finales agrupados por familia/variante. |
| `CLASSIFICATION_REPORTS`, `SGD_REPORTS`, `RNA_REPORTS`, `SVM_REPORTS`, `LINEAR_SVC_REPORTS` | Reportes y gráficos de evaluación. |
| `OPTIMIZATION_RESULTS`, `RNA_RESULTS`, `RNA_CHECKPOINTS`, `SVM_CHECKPOINTS`, `SGD_CHECKPOINTS`, `TRAINING_CACHE` | Estudios, estado, checkpoints reanudables y cachés temporales de entrenamiento. |
| `VECTORIZADORES` | Vectorizadores persistidos y caches reutilizables del motor. |
| `PIPELINE_PLAN`, `PIPELINE_STATE`, `PIPELINE_LOGS` | Plan, estado y logs del scheduler. |
| `DRIVE_REMOTE_MANIFEST`, `DRIVE_DOWNLOAD_MANIFEST`, `RNA_DRIVE_BUNDLE` | Manifiestos y paquete RNA para Drive. |

Los artefactos grandes son locales e ignorados por Git. El RAR raíz es un paquete que se actualiza de forma independiente; entrenar no lo regenera.

Funciones de ruta/configuración:

- `ruta_limitada(path, limit)`: valida un límite positivo y añade `_limit_N` antes de la extensión; con `None`, conserva el destino original.
- `rna_report_dir(embedding)`: crea el subdirectorio de reportes RNA para BOW, TF-IDF monograma/bigrama o FastText.
- `cargar_negaciones()` y `cargar_resultados_sgd()`: leen JSON local; retornan una estructura vacía si el archivo falta o está vacío.

## Utilidades compartidas (`src/utils.py`)

| Función | Uso |
|---|---|
| `ejecutar_etapa(nombre, funcion, ...)` | Mide tiempo y RAM, informa progreso periódico y vuelve a lanzar errores de la etapa. |
| `extractor_reviews(df)` | Normaliza/tokeniza `reviews`, filtra stopwords inglesas salvo negaciones y retorna textos. |
| `obtener_limit()`, `agregar_argumento_limit(...)` | Convención compartida para `--limit`. |
| `verificar_recursos_nltk()` | Comprueba y descarga `punkt_tab`/`stopwords` cuando falta el recurso. |
| `verificar_embeddings()` | Prepara las matrices completas que necesita el flujo SGD; no selecciona automáticamente matrices limitadas. |
| `entrenar(...)`, `modelo_sin_scaler(...)`, `modelo_con_scaler(...)` | Entrenamiento/evaluación clásica y agrupación de reportes, matrices y curvas. |
| `optimizar_sin_scaler(...)`, `optimizar_con_scaler(...)` | Helpers de búsqueda GridSearch disponibles para los flujos que los usan; no forman parte del SGD activo. |

El módulo `training.data` proporciona `load_sentiment_labels()` y `CLASS_NAMES` para convertir etiquetas originales 0–4 en `negative`, `neutral`, `positive`.

## Entrenamiento, archivos y memoria

- `training.rna.SentimentMLP` define el MLP compartido por entrenamiento e inferencia.
- RNA conserva matrices dispersas y prepara minibatches; el lote predeterminado es 2048. Para matrices amplias, `SelectKBest(chi2)` se ajusta con train y cachea columnas seleccionadas en `TRAINING_CACHE`.
- RNA guarda el modelo final `.pt`, metadatos JSON y, si corresponde, el scaler `.joblib` en `RNA_MODELS`. Optuna y checkpoints conservan rutas separadas.
- `training.svm` serializa pipelines completos en `SVM_MODELS`, con metadatos y artefactos de evaluación por representación y balanceo.
- `training.sgd` escribe modelos bajo `models/sgd_opt/` y reportes/checkpoints en sus rutas dedicadas.
- `training.linear_svc` guarda sus modelos en `LINEAR_SVC_MODELS`, aunque este módulo no es un entrypoint activo del catálogo CLI vigente.

## Inferencia (`src/motor/motor_de_inferencia.py`)

| Función / estado | Comportamiento |
|---|---|
| `available_models()` | Escanea modelos `.joblib`/`.pkl` y metadatos RNA en las carpetas canónicas; informa dependencias faltantes. |
| `infer(review, model_id)` | Carga/reutiliza el modelo, prepara características, predice sentimiento y probabilidades. Acepta la misma selección usada por Mallow. |
| `loaded_model_ids()` | Devuelve IDs de modelos cargados en memoria. |
| `render_models_status()` | Renderiza disponible, cargado, incompleto o fallo de carga para el panel Motores. |
| `_MODEL_CACHE` | Mantiene estimadores RNA/sklearn hasta que termina el proceso; no tiene expulsión automática. |
| `_VECTORIZER_CACHE` | Cachea vectorizadores en memoria por representación y número esperado de características. |
| `_vectorizer(...)` | Reutiliza cache local serializada si es compatible; si es necesario reconstruye desde vectorizador o vocabulario y dataset limpio. No reconstruye FastText sin `ft_vect.pkl`. |
| `submit_background_task(...)`, `background_job_status(...)`, `forget_background_job(...)` | Encola tareas, informa estado/tiempo/etapa, recoge resultado o error y elimina el registro de trabajo terminado. |
| `motor(vectorizador, entrada, modelo)` | Adaptador simple de compatibilidad para transformar y clasificar una entrada. |

Un `ThreadPoolExecutor(max_workers=1)` compartido ejecuta carga, inferencia individual y lotes fuera del callback de interfaz. La cola es serial: una tarea puede esperar mientras termina la anterior. Un contexto de hilo asocia los eventos de log con el ID de trabajo. El logger `mallow.inference` escribe `logs/mallow.log`, 5 MB por archivo y tres respaldos rotativos; registra inicio/fin/error por etapa y heartbeat cada 15 segundos mientras una etapa sigue activa.

## Mallow (`src/mellow_frontend/` y `src/mellow_frontend/mellow/`)

- `mellow_frontend.app.main()` resuelve `--public`, descubre motores, construye la aplicación Gradio y la lanza en `127.0.0.1:7860`; con `--public` solicita `0.0.0.0` y un enlace compartido de Gradio.
- `mellow.ui.layout` arma navegación y páginas de inicio, inferencia individual, lotes CSV, estado de motores, feedback e historial.
- `mellow.core.inference` inicia una tarea de inferencia y consulta el estado del worker. El historial y feedback se guardan en `gr.State` de la sesión, no en una base de datos persistente.
- `mellow.core.batch` lee el CSV, procesa reseñas secuencialmente mediante `infer`, y escribe el resultado en un CSV temporal descargable.
- `mellow.ui.pages.workers` muestra el estado actualizado de los modelos.

Gradio mantiene una cola de eventos con límite de concurrencia 16; eso no aumenta el pool del motor, que permanece en un worker. Las cachés y modelos cargados ocupan RAM mientras viva la app.

## Catálogo y ejecución programada

`list_tools.load_catalog()` lee `JSON_COMMANDS`; `sync_project()` refleja los entrypoints activos y paquetes en `pyproject.toml`. Alta, modificación y baja se hacen con `list --add`, `list --modify NAME` y `list --remove NAME`; `--sync` reconcilia la configuración.

`src/schedule.py` lee el catálogo y `PIPELINE_PLAN`, valida dependencias/salidas, ejecuta cada comando como proceso Poetry y registra estado/logs. `--workers` solo paraleliza comandos contiguos con igual grupo. Este pool no comparte memoria con el worker de Mallow.

## Disponibilidad local revisada

El inventario actual contiene 18 pesos RNA (incluye dos archivos BERT experimentales), 8 escaladores RNA, 8 pipelines SVM y 8 modelos SGD. Hay vectorizador BoW y `ft_vect.pkl`, además de caches serializadas para BoW y TF-IDF. `models/linear_svc/` no contiene modelos en el inventario revisado. El motor admite RNA BoW/TF-IDF/FastText y clasificadores sklearn compatibles; BERT no aparece como representación de inferencia. Los conteos describen el estado revisado, no garantizan que esos archivos estén en otra copia del repositorio.
