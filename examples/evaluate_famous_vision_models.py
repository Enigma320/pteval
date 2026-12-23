"""Evaluate several torchvision classification models with ``evaluate_models``."""
import torch

from pteval import evaluate_models

try:
    from torchvision import models as tvms
except ImportError as exc:
    raise ImportError(
        "This example needs torchvision. Install it with: "
        "pip install torchvision"
    ) from exc

# Curated classification models that accept a 224x224 input (except inception).
MODEL_NAMES = [
    "alexnet",
    "densenet121",
    "efficientnet_b0",
    "googlenet",
    "inception_v3",
    "mobilenet_v2",
    "resnet18",
    "resnet34",
    "resnet50",
    "squeezenet1_0",
    "vgg11",
]


def main():
    b_size = 1
    inputs_224 = torch.randn(b_size, 3, 224, 224)
    inputs_299 = torch.randn(b_size, 3, 299, 299)

    models_dict = {}
    inputs_dict = {}

    for name in MODEL_NAMES:
        try:
            if hasattr(tvms, "get_model"):
                model = tvms.get_model(name, weights=None)
            else:
                model = getattr(tvms, name)(pretrained=False)
        except Exception as exc:
            print(f"Skipping {name}: {exc}")
            continue

        models_dict[name] = model.eval()
        inputs_dict[name] = inputs_299 if "inception" in name else inputs_224

    print("\nList of models:", list(models_dict.keys()))
    print("\nThe evaluation has begun...\n")

    evaluate_models(models=models_dict, inputs=inputs_dict)


if __name__ == "__main__":
    main()
