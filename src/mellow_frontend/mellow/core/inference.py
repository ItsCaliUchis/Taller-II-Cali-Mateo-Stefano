from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any

import gradio as gr

from motor.motor_de_inferencia import infer
from motor.motor_de_inferencia import background_job_status, forget_background_job, submit_background_task
from .history import render_history

CLASSES = ("negative", "neutral", "positive")


def _feedback_button_updates(content: dict[str, Any], *, enabled: bool):
    return (
        gr.update(value=content["feedback"]["yes_button"], interactive=enabled),
        gr.update(value=content["feedback"]["no_button"], interactive=enabled),
    )


def probability_panel(probabilities: dict[str, float], result: str, content: dict[str, Any]) -> str:
    labels = content["sentiment"]
    rows = []
    for key in CLASSES:
        percentage = probabilities[key] * 100
        rows.append(
            f"""
            <div class="prob-row">
              <div class="prob-meta"><span class="{key}">{labels[key]}</span><b>{percentage:.1f}%</b></div>
              <div class="prob-track"><span class="prob-fill {key}" style="width:{percentage:.1f}%"></span></div>
            </div>
            """
        )
    return f"""
    <div class="result-card juicy-enter">
      <div class="result-topline">
        <span class="eyebrow">{content['result']['estimated']}</span>
        <span class="demo-tag">{content['result']['tag']}</span>
      </div>
      <div class="result-verdict {result}">
        <span class="verdict-dot"></span>
        <div><small>{content['result']['detected']}</small><strong>{labels[result]}</strong></div>
      </div>
      <div class="prob-title">{content['result']['distribution']}</div>
      {''.join(rows)}
      <p class="result-note">{content['result']['note']}</p>
    </div>
    """


def run_single(review: str, engine: str, history: list[dict[str, Any]] | None, content: dict[str, Any]):
    if not review or not review.strip():
        return (
            f"<div class='empty-result'>{content['inference']['empty_result']}</div>",
            history or [],
            content["inference"]["empty_status"],
            None,
            *_feedback_button_updates(content, enabled=False),
            None,
            gr.update(active=False),
            gr.update(interactive=True),
        )

    job_id = submit_background_task(
        infer, review, engine, task_type="single inference",
        metadata={"review": review.strip(), "model_id": engine},
    )
    return (
        f"<div class='empty-result'>{content['inference']['background_started']}</div>",
        history or [],
        content["inference"]["background_status"].format(seconds=0, stage="En cola"),
        None,
        *_feedback_button_updates(content, enabled=False),
        job_id,
        gr.update(active=True),
        gr.update(interactive=False),
    )


def poll_single(job_id, history, content):
    if not job_id:
        return (gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), None, gr.update(active=False), gr.skip(), gr.update(interactive=True))
    job = background_job_status(job_id)
    if job is None:
        return (
            gr.skip(), gr.skip(), "No se encontró el trabajo de inferencia.", None,
            *_feedback_button_updates(content, enabled=False), None,
            gr.update(active=False), gr.skip(), gr.update(interactive=True),
        )
    if job["state"] in {"queued", "running"}:
        status = content["inference"]["background_status"].format(
            seconds=int(job["elapsed"]), stage=job["stage"]
        )
        return (gr.skip(), gr.skip(), status, gr.skip(), gr.skip(), gr.skip(), job_id, gr.update(active=True), gr.skip(), gr.update(interactive=False))

    previous = history or []
    if job["state"] == "failed":
        error = escape(job["error"] or "Error sin detalle")
        result = f"<div class='error-box'>Falló la inferencia: {error}</div>"
        status = f"Inferencia fallida después de {job['elapsed']:.1f} s. Revisá logs/mallow.log."
        latest = None
        yes_button, no_button = _feedback_button_updates(content, enabled=False)
    else:
        prediction = job["result"]
        probabilities, sentiment = prediction["probabilities"], prediction["prediction"]
        review = job["metadata"].get("review", "")
        selected_id = job["metadata"].get("model_id")
        label = next((label for label, value in content["engines"] if value == selected_id), selected_id)
        latest = {
            "text": review,
            "engine": label,
            "result": sentiment,
            "probabilities": probabilities,
            "created_at": datetime.now().strftime("%d/%m/%Y %H:%M"),
            "feedback_submitted": False,
        }
        previous = [latest, *previous][:30]
        result = probability_panel(probabilities, sentiment, content)
        status = content["inference"]["status"].format(label=content["sentiment"][sentiment], engine=label)
        yes_button, no_button = _feedback_button_updates(content, enabled=True)
    forget_background_job(job_id)
    return (
        result,
        previous,
        status,
        latest,
        yes_button,
        no_button,
        None,
        gr.update(active=False),
        render_history(previous, content),
        gr.update(interactive=True),
    )

