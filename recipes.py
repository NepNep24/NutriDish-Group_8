import csv
from pathlib import Path


CSV_PATH = Path(__file__).resolve().parent / "recipes.csv"
REQUIRED_COLUMNS = {"ingredient", "dish", "cost_php", "ingredients", "steps"}


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def load_recipes() -> dict[str, list[dict]]:
    recipes: dict[str, list[dict]] = {}

    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{CSV_PATH.name} is missing required columns: {missing}")

        for row_number, row in enumerate(reader, start=2):
            ingredient = (row["ingredient"] or "").strip().lower()
            name = (row["dish"] or "").strip()
            raw_cost = (row["cost_php"] or "").strip()
            ingredient_list = _split_list(row["ingredients"] or "")
            steps = [
                step.strip()
                for step in (row["steps"] or "").splitlines()
                if step.strip()
            ]

            if not ingredient or not name or not ingredient_list or not steps:
                raise ValueError(
                    f"{CSV_PATH.name} row {row_number} has a missing required value."
                )

            try:
                cost = float(raw_cost)
            except ValueError as error:
                raise ValueError(
                    f"{CSV_PATH.name} row {row_number} has an invalid cost: "
                    f"{raw_cost!r}."
                ) from error

            recipes.setdefault(ingredient, []).append(
                {
                    "name": name,
                    "ingredients": ingredient_list,
                    "instructions": steps,
                    "cost_per_serving_php": cost,
                }
            )

    return recipes


RECIPES = load_recipes()


def get_recipes(
    label: str,
    confidence: float,
    threshold: float = 0.70,
) -> list[dict] | None:
    label = label.strip().lower().replace(" ", "_")

    if label == "not_an_ingredient" or confidence < threshold:
        return None

    return RECIPES.get(label, [])
