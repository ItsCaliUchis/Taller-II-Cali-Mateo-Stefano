from __future__ import annotations

import argparse

import gradio as gr
from motor.motor_de_inferencia import available_models, LOGGER

from mellow_frontend.mellow.content import load_content
from mellow_frontend.mellow.core.batch import poll_batch, start_batch
from mellow_frontend.mellow.core.inference import poll_single, run_single
from mellow_frontend.mellow.core.feedback import submit_feedback
from mellow_frontend.mellow.core.history import render_feedback, render_history
from mellow_frontend.mellow.ui.layout import build_layout
from mellow_frontend.mellow.ui.pages import bind_pages
from mellow_frontend.mellow.ui.styles import CSS


CONTENT = load_content()

def main(argv=None):
    parser = argparse.ArgumentParser(description="Inicia Mallow y el motor de inferencia.")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Crea un enlace público temporal de Gradio para compartir la app.",
    )
    args = parser.parse_args(argv)

    models = available_models()
    LOGGER.info("mallow_started discovered_models=%d public=%s", len(models), args.public)
    choices = [(item["label"], item["id"]) for item in models if not item.get("missing")]
    CONTENT["engines"] = choices or [("No hay modelos disponibles", "")]
    with gr.Blocks(title=CONTENT["app"]["title"]) as demo:
        state = {
            "history": gr.State([]),
            "feedback": gr.State([]),
            "latest_entry": gr.State(None),
            "single_job": gr.State(None),
        }

        pages, controls = build_layout(CONTENT)
        bind_pages(
            pages=pages,
            controls=controls,
            state=state,
            content=CONTENT,
            run_single=run_single,
            start_batch=start_batch,
            submit_feedback=submit_feedback,
            render_history=render_history,
            render_feedback=render_feedback,
            poll_single=poll_single,
            poll_batch=poll_batch,
        )

    demo.queue(default_concurrency_limit=16)
    demo.launch(
        server_name="0.0.0.0" if args.public else "127.0.0.1",
        theme=gr.themes.Soft(
            primary_hue="pink",
            secondary_hue="stone",
            neutral_hue="slate",
            radius_size="lg",
            spacing_size="md",
        ),
        css=CSS,
        server_port=7860,
        share=args.public,
    )
