# Documentación

Esta carpeta documenta el estado implementado en el repositorio. El catálogo ejecutable es `src/commands.info.json`; las rutas locales se centralizan en `src/config.py`.

- [Arquitectura](arquitectura.md): ETL, representaciones, entrenamiento, inferencia y frontend monolítico.
- [Comandos](comandos.md): descripción rápida de los entrypoints activos del catálogo `list_tools`.
- [Optimización](optimizacion.md): planificador, evaluación/entrenamiento, cachés, worker de Mallow, concurrencia, memoria y logs.
- [Referencia](referencia.md): configuración, rutas, funciones compartidas, threading, motor, frontend y disponibilidad revisada.
- [Descargas desde Drive](drive_downloader.md): inventarios, manifiesto, descargas y bundle RNA.

Los modelos, datasets y caches locales están excluidos de Git. Los conteos de artefactos documentados corresponden al inventario de la última revisión y pueden cambiar entre equipos.
