# Mallow · Sentiment Lab

Mallow es el frontend Gradio del monolito. `poetry run app` y `poetry run frontend` inician la misma aplicación; `--public` solicita un enlace compartible temporal. Sin esa opción, queda enlazada a localhost. La inferencia no requiere un servicio o proceso separado.

El selector consulta el catálogo del motor en `models/` y solo permite elegir motores que tengan sus artefactos requeridos. Soporta clasificadores SGD/SVM/LinearSVC compatibles y RNA para BoW, TF-IDF y FastText. Los RNA escalados requieren su `.joblib`; FastText requiere `vectorizadores/ft_vect.pkl`. El inventario actual contiene 8 SGD, 8 SVM, variantes RNA para las cuatro representaciones implementadas y no contiene modelos en `models/linear_svc/`; hay dos pesos BERT experimentales que el motor no expone.

Las páginas cubren inicio, inferencia individual, inferencia por CSV, estado de motores, feedback e historial. Historial y feedback son estado de sesión de Gradio y no persisten al reiniciar.

## Trabajo de inferencia

Las cargas, inferencias y lotes se envían al worker serial compartido del motor (`ThreadPoolExecutor` de un hilo), así la interfaz puede seguir respondiendo y mostrando estado. Las cargas ocurren bajo demanda. Modelos y vectorizadores quedan en caché de memoria durante la vida del proceso. Los vectorizadores reconstruidos se guardan bajo `vectorizadores/inference_*.pkl` para reutilizarlos en otras sesiones.

El CSV acepta las columnas `text`, `review`, `reviews`, `review_text` o `content` y, si ninguna aparece, usa la primera. Omite filas vacías, agrega sentimiento y probabilidades, y ofrece un CSV descargable. Procesa las filas secuencialmente y carga el archivo completo en memoria.

Los eventos y errores se registran en `logs/mallow.log` con rotación (5 MB por archivo, tres copias). El panel Motores muestra disponible sin carga, cargado, incompleto o error de carga. Consulta la [arquitectura](../../docs/arquitectura.md), [comandos](../../docs/comandos.md) y [optimización](../../docs/optimizacion.md).
