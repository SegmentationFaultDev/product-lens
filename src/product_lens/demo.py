import gradio as gr

from .api import get_search
from .core import ARTIFACTS


def find(image):
    if image is None or image.width * image.height > 16_000_000:
        raise gr.Error("Choose an image up to 16 megapixels")
    results = get_search().search(image)
    return [
        (str(ARTIFACTS / row["image"]), f"{row['name']} | score={row['score']:.3f}")
        for row in results
    ]


with gr.Blocks(title="Product Lens") as demo:
    gr.Markdown("# Product Lens\nImage → 10 similar catalog products. CLIP + FAISS.")
    image = gr.Image(type="pil", label="Query image")
    button = gr.Button("Find products", variant="primary")
    gallery = gr.Gallery(label="Nearest products", columns=5)
    button.click(find, image, gallery)
    gr.Examples([str(ARTIFACTS / f"example-{i}.jpg") for i in range(3)], image)
    gr.Markdown(
        "Pilot on 1,200 catalog items. Evaluation uses simulated transformations, not real phone photos."
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
