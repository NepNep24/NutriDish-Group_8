from PIL import Image
import gradio as gr

from model_predictor import predict
from recipes import get_recipes


def predict_and_recommend(img: Image.Image):
    if img is None:
        return "Please upload an image.", ""

    try:
        label, confidence = predict(img)
    except Exception as error:
        return "The image could not be analyzed.", f"Error: {error}"

    recipes = get_recipes(label, confidence)

    if recipes is None:
        return (
            f"Could not identify an ingredient confidently "
            f"(confidence: {confidence:.0%}).",
            "Please upload a clearer photo of an ingredient "
            "from these categories: Potato, Tomato, Egg, Carrot, or Cabbage.",
        )

    if not recipes:
        return f"Identified: {label.title()} ({confidence:.0%} confidence)", ""

    prediction_text = (
        f"Identified: {label.title()} "
        f"(confidence: {confidence:.0%})"
    )

    recipe_cards = "\n\n".join(
        f"### {recipe['name']}\n"
        f"**Estimated cost:** ₱{recipe['cost_per_serving_php']:.2f} per serving\n"
        f"**Ingredients:** {', '.join(recipe['ingredients'])}\n\n"
        f"**Instructions:**\n"
        + "\n".join(
            f"{index}. {instruction}"
            for index, instruction in enumerate(
                recipe["instructions"], start=1
            )
        )
        for recipe in recipes
    )

    return prediction_text, recipe_cards


demo = gr.Interface(
    fn=predict_and_recommend,
    inputs=gr.Image(type="pil", label="Upload an ingredient photo"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Markdown(label="Recommended Filipino Recipes"),
    ],
    title="NutriDish",
    description=(
        "Identify an ingredient and get affordable Filipino recipe "
        "recommendations with estimated costs per serving."
    ),
)


if __name__ == "__main__":
    demo.launch()
