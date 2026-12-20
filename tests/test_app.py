import logging

import pytest
from PIL import Image

import app


def test_missing_image_prompts_for_upload():
    message, recipes = app.predict_and_recommend(None)

    assert message == "Please upload an ingredient photo."
    assert recipes == ""


def test_image_input_keeps_upload_camera_and_clipboard_sources():
    image_input = app.demo.input_components[0]

    assert set(image_input.sources) == {"upload", "webcam", "clipboard"}


def test_webcam_capture_is_limited_to_model_suitable_resolution():
    constraints = app.demo.input_components[0].webcam_options.constraints

    assert constraints["video"]["width"]["max"] == 640
    assert constraints["video"]["height"]["max"] == 480


@pytest.mark.parametrize("label", ("potato", "tomato", "egg", "carrot", "cabbage"))
def test_randomly_selected_recipe_matches_predicted_ingredient(monkeypatch, label):
    from recipes import get_recipes

    recipe_options = get_recipes(label, 0.95)
    selected_recipe = recipe_options[-1]
    monkeypatch.setattr(app, "predict", lambda image: (label, 0.95))
    monkeypatch.setattr(app.random, "choice", lambda options: options[-1])

    prediction, recipe_card = app.predict_and_recommend(Image.new("RGB", (10, 10)))

    assert f"Identified: {label.title()} (confidence: 95%)" == prediction
    assert f"### {selected_recipe['name']}" in recipe_card
    assert "Ingredients:" in recipe_card
    assert "Instructions:" in recipe_card
    assert all(
        f"### {recipe['name']}" not in recipe_card
        for recipe in recipe_options[:-1]
    )


@pytest.mark.parametrize(
    ("label", "confidence", "expected"),
    [
        ("not_an_ingredient", 0.99, "No supported ingredient detected"),
        ("tomato", 0.69, "Ingredient unclear"),
    ],
)
def test_unrecognized_or_unclear_image_requests_a_clear_photo(
    monkeypatch, label, confidence, expected
):
    monkeypatch.setattr(app, "predict", lambda image: (label, confidence))

    prediction, guidance = app.predict_and_recommend(Image.new("RGB", (10, 10)))

    assert expected in prediction
    assert "JPG, JPEG, and PNG" in guidance
    assert "potato, tomato, egg, carrot, or cabbage" in guidance


def test_analysis_failure_is_logged_and_shown_to_user(monkeypatch, caplog):
    def fail_prediction(image):
        raise ValueError("invalid image data")

    monkeypatch.setattr(app, "predict", fail_prediction)

    with caplog.at_level(logging.ERROR):
        prediction, guidance = app.predict_and_recommend(Image.new("RGB", (10, 10)))

    assert "couldn't analyze" in prediction
    assert "check the app's terminal" in guidance
    assert "invalid image data" in caplog.text
