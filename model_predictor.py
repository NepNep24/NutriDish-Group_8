from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras.models import load_model
import h5py
from keras.src.legacy.saving import saving_utils


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "keras_model.h5"
LABELS_PATH = BASE_DIR / "labels.txt"


class CompatibleDepthwiseConv2D(keras.layers.DepthwiseConv2D):
    def __init__(self, *args, groups=None, **kwargs):
        super().__init__(*args, **kwargs)


def load_class_names() -> list[str]:
    names = []

    with LABELS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(" ", 1)
            name = parts[1] if len(parts) == 2 else parts[0]
            names.append(normalize_label(name))

    return names


def normalize_label(label: str) -> str:
    label = label.strip().lower()
    if label.startswith("not an ingre"):
        return "not_an_ingredient"
    if label in {"cabbage", "cabbages"}:
        return "cabbage"
    return label


class_names = load_class_names()
def load_compatible_model():
    try:
        return load_model(
            MODEL_PATH,
            compile=False,
            custom_objects={"DepthwiseConv2D": CompatibleDepthwiseConv2D},
        )
    except (TypeError, ValueError):
        with h5py.File(MODEL_PATH, "r") as h5_file:
            raw_config = h5_file.attrs["model_config"]
            import json

            config = json.loads(
                raw_config.decode("utf-8")
                if isinstance(raw_config, bytes)
                else raw_config
            )

            base_config = config["config"]["layers"][1]["config"]["layers"][1]
            base_model = saving_utils.model_from_config(
                base_config,
                custom_objects={
                    "DepthwiseConv2D": CompatibleDepthwiseConv2D,
                },
            )

            weight_root = h5_file["model_weights"]
            base_weights = weight_root["sequential_1"]

            for layer in base_model.layers:
                if layer.name not in base_weights:
                    continue

                weight_group = base_weights[layer.name]
                weight_arrays = []
                used_names = set()

                for variable in layer.weights:
                    variable_name = variable.name.split("/")[-1].split(":")[0]
                    matching_names = [
                        name
                        for name in weight_group.keys()
                        if name not in used_names
                        and name.split(":")[0] == variable_name
                    ]
                    if not matching_names:
                        matching_names = [
                            name
                            for name in weight_group.keys()
                            if name not in used_names
                            and tuple(weight_group[name].shape)
                            == tuple(variable.shape)
                        ]

                    if len(matching_names) != 1:
                        raise RuntimeError(
                            f"Could not uniquely match saved weights for "
                            f"{layer.name}.{variable_name}."
                        )

                    weight_name = matching_names[0]
                    weight_arrays.append(weight_group[weight_name][:])
                    used_names.add(weight_name)

                if weight_arrays:
                    layer.set_weights(weight_arrays)

            inputs = base_model.input
            features = base_model.outputs[0]
            features = keras.layers.GlobalAveragePooling2D()(features)
            features = keras.layers.Dense(100, activation="relu")(features)
            outputs = keras.layers.Dense(
                len(class_names),
                activation="softmax",
                use_bias=False,
            )(features)
            compatible_model = keras.Model(inputs=inputs, outputs=outputs)

            classifier_weights = weight_root["sequential_3"]

            dense1 = compatible_model.layers[-2]
            dense1_group = classifier_weights["dense_Dense1"]
            dense1.set_weights([
                dense1_group["kernel:0"][:],
                dense1_group["bias:0"][:],
            ])

            dense2 = compatible_model.layers[-1]
            dense2_group = classifier_weights["dense_Dense2"]
            dense2.set_weights([dense2_group["kernel:0"][:]])

            return compatible_model


model = load_compatible_model()


def predict(img: Image.Image) -> tuple[str, float]:
    if img is None:
        raise ValueError("An image is required.")

    img = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    pixels = np.asarray(img, dtype=np.float32)
    pixels = pixels.reshape(1, 224, 224, 3)
    pixels = (pixels / 127.5) - 1

    probabilities = model.predict(pixels, verbose=0)[0]
    index = int(np.argmax(probabilities))

    if index >= len(class_names):
        raise RuntimeError("The model returned more classes than labels.txt contains.")

    return class_names[index], float(probabilities[index])
