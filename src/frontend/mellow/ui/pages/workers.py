import gradio as gr

from motor.motor_de_inferencia import render_models_status


def build_workers_page(content):
    with gr.Column(visible=False) as page:
        gr.HTML(content["html"]["workers_heading"])
        status = gr.HTML(render_models_status())
        refresh = gr.Button("Actualizar estado", variant="secondary")
        gr.HTML(content["html"]["workers_note"])
    return page, {"status": status, "refresh": refresh}
