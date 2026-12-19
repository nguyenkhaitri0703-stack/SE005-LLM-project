"""Giao diện web một màn hình: tải ảnh, bấm nút, xem nhãn."""
import gradio as gr
from classifier import classify


def on_click(image_path):
    if not image_path:
        raise gr.Error("Please upload a photo first.")
    try:
        label, raw, request = classify(image_path)
    except (RuntimeError, OSError) as error:
        raise gr.Error(str(error)) from error
    return label, {"request": request, "raw_output": raw}


with gr.Blocks(title="Waste Classifier", analytics_enabled=False) as demo:
    gr.Markdown(
        "# Waste Classifier\n"
        "Upload a photo of **one** item. The app labels it as paper, plastic, metal, "
        "organic waste, not waste, or unknown."
    )
    with gr.Row():
        image = gr.Image(type="filepath", label="Photo", sources=["upload", "webcam"])
        with gr.Column():
            label = gr.Textbox(label="Category", interactive=False)
            button = gr.Button("Classify", variant="primary")
    with gr.Accordion("What did the app send to the model?", open=False):
        details = gr.JSON()

    button.click(on_click, inputs=image, outputs=[label, details])

if __name__ == "__main__":
    demo.launch()  # trong Docker, địa chỉ và cổng lấy từ biến môi trường
