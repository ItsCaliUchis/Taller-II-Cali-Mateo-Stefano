import gradio as gr


def build_batch_page(content):
    with gr.Column(visible=False) as page:
        gr.HTML(content["html"]["batch_heading"])
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Group(elem_classes="soft-card"):
                    gr.HTML(content["html"]["batch_card_heading"])
                    gr.HTML(content["html"]["english_notice"])
                    file = gr.File(
                        label=content["batch"]["file_label"],
                        file_types=[".csv"],
                        type="filepath",
                        elem_classes="batch-file-control",
                    )
                    engine = gr.Dropdown(
                        choices=content["engines"],
                        value=(content["engines"][0][1] if isinstance(content["engines"][0], tuple) else content["engines"][0]),
                        label=content["batch"]["engine_label"],
                        elem_id="batch-engine-select",
                    )
                    run = gr.Button(content["batch"]["run_button"], variant="primary")
                    timer = gr.Timer(value=1, active=False)
            with gr.Column(scale=3):
                summary = gr.HTML(content["html"]["batch_placeholder"])
                preview = gr.Dataframe(
                    headers=[content["batch"]["preview_review"], content["batch"]["preview_sentiment"]],
                    datatype=["str", "str"],
                    type="array",
                    interactive=False,
                    wrap=True,
                    max_height=290,
                    column_widths=["76%", "24%"],
                    elem_id="batch-preview",
                )
                download = gr.File(
                    label=content["batch"]["download_label"],
                    elem_classes="batch-download-control",
                )
    return page, {
        "file": file, "engine": engine, "run": run,
        "summary": summary, "preview": preview, "download": download,
        "job_id": gr.State(None), "timer": timer,
    }
