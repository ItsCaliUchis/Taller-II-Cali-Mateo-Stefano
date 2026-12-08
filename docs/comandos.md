# Comandos disponibles

El catálogo de referencia es `src/commands.info.json`. `poetry run list` muestra los comandos activos; `poetry run list --all` incluye retirados. La columna «CLI» es el nombre que se invoca con Poetry. Los comandos que declaran ayuda aceptan `--help`; `list` permite consultar el catálogo completo.

## Datos, preparación y representaciones

| CLI | Función | Uso principal |
|---|---|---|
| `extractor` | Extrae reseñas de la API y guarda `data/dataset_raw.csv`. | `--size N` limita a N miles de filas; `--overwrite` o `--no-confirm` omite la confirmación de reemplazo. |
| `explore` | Analiza el dataset raw: columnas, nulos e información de etiquetas. | Sin opciones. |
| `clean` | Normaliza las reseñas y escribe `data/dataset_clean.csv`. | Sin opciones. |
| `bow` | BoW disperso y vocabulario CSV. | `--limit N` procesa una muestra. |
| `idfMonogram` | TF-IDF de unigramas y vocabulario. | `--limit N`. |
| `idfBigram` | TF-IDF de bigramas y vocabulario. | `--limit N`. |
| `fasttext` | FastText agregado por reseña y vocabulario. | `--limit N`. |
| `bert` | Representación contextual BERT. | `--limit N`; requiere pesos disponibles localmente o descargables. |
| `elmo` | Representación contextual ELMo. | `--limit N`; requiere sus pesos. |

Los comandos compatibles escriben `_limit_N` en las salidas parciales. Las matrices limitadas no deben mezclarse con etiquetas o modelos entrenados sobre el corpus completo.

## Entrenamiento y modelos

| CLI | Función | Opciones relevantes |
|---|---|---|
| `sgd` | Evalúa clasificadores SGD sobre BoW, TF-IDF y FastText; genera reportes y curvas. | `--jobs N`, `--full-evaluation`, `--no-plots`. |
| `rna` | Entrena MLP para BoW, TF-IDF mono/bigrama y FastText, con/sin escalado y baseline/Optuna. | `--embedding`, `--scale`/`--no-scale`, `--device auto|cuda|cpu`, `--epochs`, `--batch-size`, `--max-features`, `--optimization-trials`, `--overwrite`, `--restart`, `--amp`/`--no-amp`. |
| `svm` | Optimiza y evalúa modelos SVM basados en LinearSVC para BoW, TF-IDF y FastText; serializa pipelines y evaluación. | `--jobs N`. |

Los artefactos finales se escriben en `models/rna/`, `models/sgd_opt/` y `models/svm/`. El módulo `training.linear_svc` y el recuperador `training.recover_rna_scalers` existen, pero no son comandos activos del catálogo actual; se invocan como módulos Python y sus opciones se consultan con `--help`.

## Aplicación y motor de inferencia

| CLI | Función | Uso |
|---|---|---|
| `app` | Inicia Mallow y el motor integrados en el mismo proceso. | `poetry run app`; `poetry run app --public` intenta crear un enlace temporal de Gradio. |
| `frontend` | Alias del mismo frontend Mallow. | Admite `--public`. |
| `EngineInference` | Abre el selector interactivo de modelos en la terminal e infiere reseñas. | `poetry run EngineInference`; descubre modelos compatibles en `models/`. |

Mallow incluye inferencia individual, CSV por lotes, estado actual de motores, historial y feedback de la sesión. El modelo se carga en el primer uso; las inferencias corren en un worker de fondo compartido y quedan serializadas. La opción `--public` depende de la conectividad con el servicio de túneles de Gradio.

## Orquestación, inventario y sincronización

| CLI | Función | Uso |
|---|---|---|
| `schedule` | Programa y supervisa una secuencia del pipeline guardada en `optimization_results/plan.json`. | `plan`, `start`, `run`, `status`, `stop`, `gui`; opciones como `--workers`, `--overwrite`, `--skip-contextual` y `--full-evaluation`. |
| `drive` | Compara y descarga artefactos desde la carpeta compartida; prepara inventarios. | `list`, `--download`, `--overwrite`, `gui`, `manifest`, `bundle-rna`. El bundle RNA se crea localmente, no se sube automáticamente. |
| `list` | Muestra y mantiene el catálogo de comandos y entrypoints de Poetry. | `--all`, `--add`, `--modify NAME`, `--remove NAME`, `--sync`; `--include` con alta o modificación. |

`test` figura como retirado y no es una herramienta activa.

## Rutas de salida

`config.py` centraliza las rutas. Modelos finales y vectorizadores no están versionados con Git. Las carpetas son `models/rna/`, `models/sgd_opt/`, `models/svm/`, `models/linear_svc/` y `vectorizadores/`. Checkpoints, estudios, caches de entrenamiento y estado del scheduler quedan en `optimization_results/`. El archivo local `modelos_entrenados.rar` reúne modelos y `.pkl` de vectorización, pero hay que actualizarlo/trasladarlo por separado.

## Ejemplos

```powershell
poetry run list
poetry run rna --embedding bow --device auto --optimization-trials 10
poetry run schedule start --workers 2
poetry run app
poetry run app --public
poetry run EngineInference
```
