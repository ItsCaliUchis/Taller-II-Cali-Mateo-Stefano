# Arquitectura del sistema

El repositorio implementa un pipeline de análisis de sentimiento y una aplicación de inferencia local. La aplicación es un **monolito**: Mallow, el catálogo de modelos y el motor de inferencia corren dentro del mismo proceso Python; no se despliegan como microservicios separados.

## Vista general

```text
Fuentes/API
   │
   ▼
Extracción → dataset_raw.csv → exploración y limpieza → dataset_clean.csv
                                                │
                                                ▼
                          Embeddings BoW / TF-IDF / FastText / BERT / ELMo
                                                │
                                                ▼
                          Entrenamiento y evaluación: SGD / RNA / SVM
                                                │
                          modelos/ + classification_reports/ + optimization_results/
                                                │
                                                ▼
Reseña o CSV → Mallow → cola de trabajo → motor de inferencia → predicción + probabilidades
```

`src/config.py` define las rutas a partir de la raíz del repositorio. La raíz se determina desde el propio módulo, `TALLER_PROJECT_ROOT` o el directorio actual. `src/commands.info.json` es el catálogo de comandos; `list_tools.py` lo sincroniza con los entrypoints de Poetry.

## ETL: extracción, exploración y limpieza

1. **Extracción** (`src/extract/extractor.py`) consulta la API por páginas de hasta 1000 reseñas y guarda `data/dataset_raw.csv`. `--size N` limita la descarga a N miles de filas; `--overwrite` y `--no-confirm` controlan la confirmación de reemplazo.
2. **Exploración** (`src/clean/exploratorio.py`) inspecciona esquema, faltantes, idioma inferido del identificador y consistencia de etiquetas.
3. **Limpieza** (`src/clean/cleanup.py`) normaliza reseñas, renombra `text` a `reviews` y produce `data/dataset_clean.csv` con los campos usados por etapas posteriores. Las etiquetas originales son 0–4; los entrenadores de sentimiento las agrupan como negativa (0–1), neutral (2) y positiva (3–4).

Las rutas y nombres están centralizados en `config.py`. La descarga, limpieza y generación de embeddings no modifican un modelo ya entrenado.

## Embeddings y representación

Los comandos de `src/preprocessing/` leen `dataset_clean.csv`, aplican limpieza lingüística compartida (`utils.extractor_reviews`) y escriben matrices en `data/`:

- **BoW** usa `CountVectorizer` y guarda una matriz dispersa y su vocabulario.
- **TF-IDF** usa `TfidfVectorizer` para monogramas o bigramas; guarda matriz dispersa y vocabulario CSV.
- **FastText** usa Gensim y combina vectores de palabras por reseña; también exporta vocabulario. El vectorizador serializado necesario en inferencia se conserva en `vectorizadores/ft_vect.pkl`.
- **BERT** y **ELMo** generan representaciones contextuales densas y dependen de sus pesos preentrenados.

Los vocabularios exportados usan `index` y `term`. `--limit N` procesa las primeras N reseñas y añade `_limit_N` a las salidas; esas matrices parciales no son intercambiables con matrices completas ni automáticamente compatibles con los modelos finales.

## Entrenamiento y persistencia

`src/training/` ofrece tres flujos expuestos en el catálogo activo:

- **SGD** evalúa clasificadores sobre BoW, TF-IDF y FastText, genera reportes y curvas de aprendizaje. Su evaluación estándar reduce el coste de las curvas; `--full-evaluation` recupera la configuración más extensa.
- **RNA** entrena un MLP por minibatches para BoW, monograma, bigrama y FastText. Compara baseline y configuración optimizada por Optuna, con y sin escalado. Aprovecha matrices dispersas y selección de características chi-cuadrado cuando exceden el umbral configurado. Guarda pesos `.pt`, escaladores `.joblib` y metadatos en `models/rna/`.
- **SVM** entrena/evalúa pipelines LinearSVC con BoW, TF-IDF y FastText, balanceados y sin balancear. Guarda los estimadores en `models/svm/` y evaluación/metadatos asociados.

El módulo `training.linear_svc` contiene otro flujo experimental que guarda en `models/linear_svc/`, pero actualmente no figura como comando activo en `list_tools`. Los modelos SGD se guardan en `models/sgd_opt/{balanced,not_balanced}/`.

Los reportes se guardan bajo `classification_reports/`. `optimization_results/` contiene estudios de Optuna, checkpoints reanudables, cachés de selección de características y estado/logs del planificador; no es el destino de los modelos finales. Los modelos y vectorizadores son archivos locales ignorados por Git. El paquete local `modelos_entrenados.rar` se actualiza por separado y no se regenera automáticamente al entrenar.

## Inferencia

`src/motor/motor_de_inferencia.py` descubre artefactos compatibles en `models/` y los presenta con su representación, familia y variante. Para RNA exige el `.pt` y metadatos correspondientes; si el modelo es escalado también necesita su escalador. Para FastText exige el vectorizador `ft_vect.pkl`. Los artefactos incompletos no se ofrecen como selección válida.

Al inferir, el motor:

1. recupera o reconstruye el vectorizador compatible con la dimensión de entrada del modelo;
2. transforma el texto con la limpieza compartida;
3. carga el estimador o los pesos RNA la primera vez;
4. calcula clase y probabilidades (o scores normalizados cuando el estimador no ofrece `predict_proba`).

Los vectorizadores reconstruidos se guardan en `vectorizadores/inference_<representación>_<dimensión>.pkl`. Las cargas exitosas se mantienen en caché durante la vida del proceso. El registro rotativo es `logs/mallow.log` (5 MB por archivo y tres rotaciones), con eventos de cola, etapas, tiempos y excepciones.

## Mallow y ejecución en segundo plano

`src/mellow_frontend/` construye la interfaz Gradio y `src/mellow_frontend/mellow/` organiza contenido, páginas y lógica de interacción. El nombre del paquete evita colisiones con el namespace `frontend` de dependencias de Gradio. Incluye inicio, inferencia individual, análisis CSV, estado de motores, feedback e historial de sesión.

La interfaz y el motor están integrados en el mismo proceso. La carga de modelos, las inferencias individuales y los lotes se envían a un `ThreadPoolExecutor` compartido de un worker. Así la petición de Gradio puede continuar consultando el estado mientras se procesa el trabajo; las tareas se atienden de a una y las siguientes esperan en cola. La cola HTTP de Gradio admite hasta 16 eventos concurrentes, pero eso no significa que se ejecuten 16 inferencias a la vez.

El lote lee el CSV completo en memoria, encuentra `text`, `review`, `reviews`, `review_text` o `content` (o usa la primera columna), omite textos vacíos y ejecuta cada fila secuencialmente por el mismo motor. Produce un CSV descargable con la predicción y las tres probabilidades. Por ello el tiempo y la memoria crecen con el tamaño del archivo.

## Carpetas principales y estado de artefactos

| Ruta | Contenido |
|---|---|
| `data/` | Datos raw/limpios, matrices `.npz`, vocabularios y manifiestos locales |
| `vectorizadores/` | Vectorizadores serializados y caches de transformación de inferencia |
| `models/rna/` | Pesos RNA, escaladores y metadatos |
| `models/sgd_opt/` | Ocho modelos SGD `.pkl` en las variantes balanceada y sin balancear |
| `models/svm/` | Ocho pipelines SVM `.joblib` por representación y balanceo |
| `models/linear_svc/` | Destino del flujo experimental LinearSVC; sin modelos detectados en el inventario actual |
| `classification_reports/` | Reportes y gráficos de evaluación por familia |
| `optimization_results/` | Optuna, checkpoints, cachés de entrenamiento y ejecución programada |
| `logs/` | Log de Mallow y el motor; local, rotativo e ignorado por Git |
| `modelos_entrenados.rar` | Paquete local de modelos y vectorizadores; no se versiona con Git |

En la revisión actual hay 18 archivos de pesos RNA (incluye dos variantes BERT experimentales), 8 escaladores RNA, 8 modelos SVM y 8 modelos SGD. El motor descubre las variantes de RNA asociadas a BoW, TF-IDF y FastText; BERT no está entre sus representaciones de inferencia. Hay vectorizadores BoW/FastText y caches de inferencia BoW/TF-IDF. La disponibilidad puede cambiar al regenerar o mover artefactos locales.
