import logging
import random

from PIL import Image
import gradio as gr

from model_predictor import predict
from recipes import get_recipes


logger = logging.getLogger(__name__)
SUPPORTED_INGREDIENTS = "potato, tomato, egg, carrot, or cabbage"
RETRY_MESSAGE = (
    "Upload a clear, well-lit close-up of one supported ingredient: "
    f"{SUPPORTED_INGREDIENTS}. Supported formats: JPG, JPEG, and PNG."
)


def predict_and_recommend(img: Image.Image | None) -> tuple[str, str]:
    if img is None:
        return "Please upload an ingredient photo.", ""

    try:
        label, confidence = predict(img)
    except Exception:
        logger.exception("Ingredient image analysis failed.")
        return (
            "We couldn't analyze this image. Please try again with a JPG, JPEG, or PNG photo.",
            "If the problem continues, check the app's terminal for details.",
        )

    if label == "not_an_ingredient":
        return (
            f"No supported ingredient detected ({confidence:.0%} model confidence).",
            RETRY_MESSAGE,
        )

    recipes = get_recipes(label, confidence)

    if recipes is None:
        return (
            f"Ingredient unclear (model confidence: {confidence:.0%}).",
            RETRY_MESSAGE,
        )

    if not recipes:
        return (
            f"No recipe is available for {label.title()} "
            f"(model confidence: {confidence:.0%}).",
            RETRY_MESSAGE,
        )

    prediction_text = (
        f"Identified: {label.title()} "
        f"(confidence: {confidence:.0%})"
    )

    recipe = random.choice(recipes)
    recipe_cards = (
        f"### {recipe['name']}\n"
        f"**Estimated cost:** ₱{recipe['cost_per_serving_php']:.2f} per serving\n"
        f"**Ingredients:** {', '.join(recipe['ingredients'])}\n\n"
        f"**Instructions:**\n"
        + "\n".join(
            f"{index}. {instruction}"
            for index, instruction in enumerate(recipe["instructions"], start=1)
        )
    )

    return prediction_text, recipe_cards


demo = gr.Interface(
    fn=predict_and_recommend,
    inputs=gr.Image(
        type="pil",
        sources=["upload", "webcam", "clipboard"],
        label="Ingredient photo (JPG, JPEG, or PNG)",
        height=320,
        webcam_options=gr.WebcamOptions(
            constraints={
                "video": {
                    "width": {"ideal": 640, "max": 640},
                    "height": {"ideal": 480, "max": 480},
                    "frameRate": {"ideal": 30, "max": 30},
                }
            }
        ),
    ),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Markdown(label="Recommended Filipino Recipe"),
    ],
    title="NutriDish",
    description=(
        "Upload, capture, or paste a clear photo of potato, tomato, egg, "
        "carrot, or cabbage to identify it and get affordable Filipino recipes. "
        "A recipe is randomly selected for each analysis."
    ),
    fill_width=True,
    submit_btn="Analyze ingredient",
    clear_btn="Upload another image",
    flagging_mode="never",
    show_progress="minimal",
)


if __name__ == "__main__":
    demo.launch(
        share=True,
        theme=gr.themes.Soft(
            primary_hue="orange",
            secondary_hue="amber",
            neutral_hue="stone",
        )
    )
