from __future__ import annotations

import csv
from html import escape
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import gradio as gr

from ..core.inference import CLASSES
from motor.motor_de_inferencia import (
    background_job_status,
    forget_background_job,
    infer,
    submit_background_task,
)

LOGGER = logging.getLogger('mallow.inference')


def start_batch(file_path: str | None, engine: str, content: dict[str, Any]):
    if not file_path:
        return content["batch"]["missing_file"], None, "", None, gr.update(active=False), gr.update(interactive=True)
    job_id = submit_background_task(
        process_csv,
        file_path,
        engine,
        content,
        task_type="CSV batch",
        metadata={"filename": Path(file_path).name, "model_id": engine},
    )
    return (
        "<div class='batch-summary'>El CSV se está procesando en segundo plano. Podés seguir usando Mallow.</div>",
        None,
        "",
        job_id,
        gr.update(active=True),
        gr.update(interactive=False),
    )


def poll_batch(job_id: str | None):
    if not job_id:
        return gr.skip(), gr.skip(), gr.skip(), None, gr.update(active=False), gr.update(interactive=True)
    job = background_job_status(job_id)
    if job is None:
        return "No se encontró el trabajo por lotes.", None, "", None, gr.update(active=False), gr.update(interactive=True)
    if job["state"] in {"queued", "running"}:
        summary = (
            "<div class='batch-summary'><strong>Procesando en segundo plano</strong>"
            f"<span>{escape(job['metadata'].get('filename', 'archivo'))} · "
            f"{escape(job['stage'])} · {int(job['elapsed'])} s</span></div>"
        )
        return summary, gr.skip(), gr.skip(), job_id, gr.update(active=True), gr.update(interactive=False)
    if job["state"] == "failed":
        output = (f"<div class='error-box'>Falló el procesamiento: {escape(job['error'] or 'Error sin detalle')}</div>", None, "")
    else:
        output = job["result"]
    forget_background_job(job_id)
    return (*output, None, gr.update(active=False), gr.update(interactive=True))


def process_csv(file_path: str | None, engine: str, content: dict[str, Any]):
    if not file_path:
        return content["batch"]["missing_file"], None, ""

    source = Path(file_path)
    started = time.perf_counter()
    LOGGER.info("batch_started file=%s model_id=%s", source.name, engine)
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample) if sample.strip() else csv.excel
            except csv.Error:
                dialect = csv.excel
            reader = csv.DictReader(handle, dialect=dialect)
            if not reader.fieldnames:
                raise ValueError(content["batch"]["missing_headers"])
            candidates = [
                name for name in reader.fieldnames
                if name.lower() in {"text", "review", "reviews", "review_text", "content"}
            ]
            text_column = candidates[0] if candidates else reader.fieldnames[0]
            rows = list(reader)

        output_rows = []
        counts = {key: 0 for key in CLASSES}
        for row in rows:
            review = (row.get(text_column) or "").strip()
            if not review:
                continue
            prediction = infer(review, engine)
            probabilities, result = prediction["probabilities"], prediction["prediction"]
            counts[result] += 1
            output_rows.append({
                **row,
                "sentiment": content["sentiment"][result],
                "negative_probability": round(probabilities["negative"], 5),
                "neutral_probability": round(probabilities["neutral"], 5),
                "positive_probability": round(probabilities["positive"], 5),
            })

        if not output_rows:
            raise ValueError(content["batch"]["no_reviews"].format(column=text_column))

        output = tempfile.NamedTemporaryFile(
            mode="w", suffix="_mellow.csv", prefix="mellow_",
            delete=False, newline="", encoding="utf-8-sig",
        )
        with output:
            writer = csv.DictWriter(output, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)

        engine_label = next((label for label, model_id in content["engines"] if model_id == engine), engine)
        summary = content["batch"]["summary"].format(
            total=len(output_rows),
            positive=counts["positive"],
            neutral=counts["neutral"],
            negative=counts["negative"],
            column=text_column,
            engine=engine_label,
        )
        preview_lines = [
            f"| {str(row.get(text_column, ''))[:72].replace('|', ' ')} | {row['sentiment']} |"
            for row in output_rows[:8]
        ]
        preview = (
            f"| {content['batch']['preview_review']} | {content['batch']['preview_sentiment']} |\n"
            "|---|---|\n" + "\n".join(preview_lines)
        )
        LOGGER.info("batch_completed file=%s rows=%d seconds=%.3f", source.name, len(output_rows), time.perf_counter() - started)
        return summary, output.name, preview

    except Exception as error:
        LOGGER.exception("batch_failed file=%s seconds=%.3f error=%s", source.name, time.perf_counter() - started, error)
        return content["batch"]["error"].format(error=escape(str(error))), None, ""
