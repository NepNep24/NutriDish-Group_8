from model_predictor import normalize_label
from recipes import get_recipes


def test_all_supported_ingredients_have_recipes():
    for label in ("potato", "tomato", "egg", "carrot", "cabbage"):
        recipes = get_recipes(label, 0.95)
        assert recipes is not None
        assert len(recipes) == 5


def test_negative_class_is_rejected():
    assert get_recipes("not_an_ingredient", 0.99) is None


def test_low_confidence_is_rejected():
    assert get_recipes("tomato", 0.69) is None


def test_recipes_include_cost_and_instructions():
    for recipe in get_recipes("cabbage", 0.95):
        assert "cost_per_serving_php" in recipe
        assert recipe["instructions"]


def test_tomato_lookup_uses_csv_dish_and_cost():
    recipe = get_recipes("tomato", 0.95)[0]
    assert recipe["name"] == "Ginisang kamatis at itlog"
    assert recipe["cost_per_serving_php"] == 25.0


def test_uploaded_cabbage_label_is_normalized():
    assert normalize_label("Cabbages") == "cabbage"
