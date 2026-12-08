# Descargas e inventario de Drive

El comando `drive` trabaja con la carpeta compartida configurada en `src/config.py`. No usa OAuth. El inventario remoto es plano y necesita `ListadoRemoto.json`; el comando prepara manifiestos y descargas, pero no sube archivos automáticamente.

## Acciones

```powershell
poetry run drive list
poetry run drive --download
poetry run drive --overwrite
poetry run drive gui
poetry run drive manifest
poetry run drive bundle-rna
```

- `list` compara los archivos locales de `data/` con el manifiesto y presenta iguales, faltantes, distintos, locales solamente y objetos remotos no inventariados.
- `--download` descarga faltantes/distintos; `--overwrite` reemplaza todos los archivos listados en el manifiesto.
- `gui` permite seleccionar archivos a descargar.
- `manifest` genera `data/ListadoRemoto.json` desde los registros que tienen `drive_id` en `ListadoDescarga.json`; calcula tamaño, SHA-256 y fechas. Hay que subir el manifiesto manualmente.
- `bundle-rna` genera `data/rna_modelos_finales.zip` a partir de `models/rna/` y reportes RNA. Incluye los 16 artefactos de modelos previstos para cuatro representaciones × baseline/optimized × escalado/sin escalado, con pesos, metadatos y escaladores requeridos. No incluye pesos BERT experimentales, checkpoints ni bases SQLite de Optuna. Requiere que estén presentes todos los archivos esperados.

`ListadoDescarga.json`, `ListadoRemoto.json` y los archivos descargados se guardan en `data/`. La descarga valida tamaño y SHA-256 en un temporal antes de reemplazar el destino. Los archivos locales que no figuran en el manifiesto no se borran. El manifiesto remoto no debe listarse a sí mismo.

## Manifiesto remoto

```json
{
  "schema_version": 1,
  "files": [
    {
      "drive_id": "ID_DEL_ARCHIVO_EN_DRIVE",
      "name": "dataset_raw.csv",
      "extension": ".csv",
      "size_bytes": 41417514,
      "created_at": "2026-11-10T18:00:00Z",
      "modified_at": "2026-11-10T18:00:00Z",
      "sha256": "<64 caracteres hexadecimales>"
    }
  ]
}
```

Las fechas remotas usan ISO-8601; `downloaded_at` se registra localmente porque varía entre copias. Si no existe un manifiesto remoto válido, el inventario local se conserva y el comando termina con error. Para compartir el ZIP RNA, se crea, se sube manualmente a la carpeta y se añade su ID de Drive al inventario antes de generar/subir el manifiesto actualizado. `modelos_entrenados.rar` es otro paquete local independiente, ignorado por Git; no se publica automáticamente con estos comandos.
