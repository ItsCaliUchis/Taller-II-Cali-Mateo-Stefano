# Taller II — Cali, Mateo y Stefano

Pipeline académico de análisis de sentimiento de reseñas de Amazon, con una aplicación local de inferencia llamada **Mallow**. El proyecto reúne extracción y preparación de datos, embeddings, entrenamiento clásico y RNA, evaluación, y una interfaz Gradio integrada con el motor en un solo proceso.

## Requisitos y puesta en marcha

- Python 3.13 o superior (la versión declarada por `pyproject.toml`) y Poetry.
- Dependencias instaladas con `poetry install`.
- Los datos, modelos y vectorizadores se almacenan localmente; no se descargan automáticamente desde Git.

```powershell
poetry install
poetry run list
poetry run app
```

`poetry run app --public` intenta generar un enlace temporal para compartir Mallow. Sin `--public`, escucha solo en `127.0.0.1`. La creación del enlace público necesita conectividad al servicio de túneles de Gradio.

## Flujo del proyecto

```text
API → extracción → dataset raw → exploración/limpieza → dataset limpio
   → BoW / TF-IDF / FastText / BERT / ELMo
   → entrenamiento y evaluación (SGD / RNA / SVM)
   → artefactos locales → motor de inferencia → Mallow
```

Las etapas CLI y sus opciones se describen en [docs/comandos.md](docs/comandos.md). La arquitectura completa de ETL, embeddings, entrenamiento, inferencia y frontend está en [docs/arquitectura.md](docs/arquitectura.md).

## Mallow y motor

Mallow permite inferir una reseña, procesar un CSV, revisar el estado de los motores y consultar historial/feedback de la sesión. La carga de modelos y el análisis se envían a un worker de fondo compartido de un hilo; la interfaz sigue respondiendo y muestra la tarea en curso. Los modelos y vectorizadores se cachean durante la vida del proceso; los vectorizadores reconstruidos también se guardan en disco. El análisis por lotes procesa las filas secuencialmente y lee el CSV completo en memoria.

```powershell
poetry run app
poetry run frontend
poetry run EngineInference
```

`app` y `frontend` inician la misma aplicación Mallow. `EngineInference` ofrece selección interactiva en la terminal. La guía de [optimización](docs/optimizacion.md) explica workers, cachés, memoria y logs.

## Ubicación y disponibilidad de artefactos

| Tipo | Ubicación |
|---|---|
| Dataset, matrices y vocabularios | `data/` |
| Vectorizadores serializados y cachés de inferencia | `vectorizadores/` |
| RNA, escaladores y metadatos | `models/rna/` |
| Modelos SGD | `models/sgd_opt/` |
| Pipelines SVM | `models/svm/` |
| Destino de LinearSVC experimental | `models/linear_svc/` |
| Reportes | `classification_reports/` |
| Checkpoints, Optuna y cachés de entrenamiento | `optimization_results/` |
| Registro de inferencia | `logs/mallow.log` |

Modelos, datasets generados, vectorizadores, logs y otros artefactos pesados están ignorados por Git. En el estado revisado hay 18 archivos de pesos RNA (incluye dos variantes BERT experimentales), 8 escaladores RNA, 8 SVM `.joblib` y 8 modelos SGD `.pkl`; no se detectaron modelos en `models/linear_svc/`. El motor ofrece solo los modelos con representación compatible y dependencias presentes.

`modelos_entrenados.rar` es un paquete local, ignorado por Git, con los modelos y vectorizadores disponibles al momento de crearlo. Entrenar modelos no actualiza automáticamente el archivo: debe regenerarse si cambian los artefactos. Para instalar otra copia, hacen falta tanto el código como los datos/vectorizadores requeridos y el paquete de modelos correspondiente.

## Documentación

- [Índice de documentación](docs/README.md)
- [Arquitectura](docs/arquitectura.md)
- [Comandos del catálogo](docs/comandos.md)
- [Optimización, cachés y concurrencia](docs/optimizacion.md)
- [Referencia de funciones, configuración y estado](docs/referencia.md)
- [Descargas e inventario de Drive](docs/drive_downloader.md)
