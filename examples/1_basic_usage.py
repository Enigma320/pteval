"""Basic ``evaluate_models`` examples: models, inputs, metrics, and export.

This file contains 9 different examples.
"""
import os
import tempfile

import torch
import torch.nn as nn

from pteval import devices, evaluate_models, metrics


class DummyTransformer(nn.Module):
    """Show how pteval supports models with ``**kwargs`` in ``forward()``."""

    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(10, 100)

    def forward(self, input_ids, token_type_ids, attention_mask, labels):
        del token_type_ids, attention_mask, labels
        return self.lin1(input_ids)


def main():
    # Implement some dummy models.
    ex_model_1 = nn.Sequential(
        nn.Conv2d(8, 16, 3),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 128, 3),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Conv2d(128, 256, 3),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 256, 3),
        nn.BatchNorm2d(256),
        nn.ReLU(),
    )

    inp_ex1 = torch.randn(1, 8, 48, 48)
    print("\n[EXAMPLE 1] Evaluate single model and single input")
    evaluate_models(models=ex_model_1, inputs=inp_ex1)

    ex_model_2 = nn.Sequential(
        nn.Conv2d(8, 512, 3),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.Conv2d(512, 1024, 3),
        nn.BatchNorm2d(1024),
        nn.ReLU(),
        nn.Conv2d(1024, 1024, 3),
        nn.BatchNorm2d(1024),
        nn.ReLU(),
    )

    print("\n[EXAMPLE 2] Evaluate list of models and single input")
    evaluate_models([ex_model_1, ex_model_2], inputs=inp_ex1)

    ex_model_3 = nn.Sequential(
        nn.Conv2d(64, 64, 5),
        nn.BatchNorm2d(64),
        nn.ReLU(),
    )
    ex_model_4 = nn.Sequential(
        nn.Linear(30, 100),
        nn.Linear(100, 10),
    )

    inp_ex2 = torch.randn(1, 64, 128, 128)
    inp_ex3 = torch.randn(1, 30)

    # Define a dictionary of models.
    models = {
        "cnn1": ex_model_1,
        "cnn2": ex_model_2,
        "cnn3": ex_model_3,
        "fc": ex_model_4,
    }

    # Define a dictionary of inputs where keys match the models dictionary.
    inp_exs = {
        "cnn1": inp_ex1,
        "cnn2": inp_ex1,
        "cnn3": inp_ex2,
        "fc": inp_ex3,
    }

    print("\n[EXAMPLE 3] Evaluate models with different inputs:")
    evaluate_models(
        models, inputs=inp_exs, smart_units_format=False, tb_cell_width=16
    )

    print("\n[EXAMPLE 4] Evaluate models with selected metrics only:")
    evaluate_models(
        models,
        inputs=inp_exs,
        metrics=["num_par", "inf_cpu"],
        devices="cpu",
        frequency_inference=25,
        tb_cell_width=20,
    )

    # Use hints. Each of these classes has its own documentation.

    print("\n[EXAMPLE 5] This is the same as the previous example, using hints:")
    evaluate_models(
        models,
        inputs=inp_exs,
        metrics=[metrics.num_par, metrics.inf_cpu],
        devices=devices.cpu,
        frequency_inference=25,
        tb_cell_width=20,
    )

    print("\n[EXAMPLE 6] Evaluate available metrics on a specific device")
    evaluate_models(models, inputs=inp_exs, devices=devices.cpu)

    # Tiny transformer-like model.
    dummy_input_former = {
        "input_ids": torch.Tensor([[101, 0, 0, 0, 0, 0, 0, 0, 0, 102]]),
        "token_type_ids": torch.Tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
        "attention_mask": torch.Tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]),
        "labels": torch.Tensor([1]),
    }

    dummy_former = DummyTransformer()

    models = {
        "cnn1": ex_model_1,
        "cnn2": ex_model_2,
        "cnn3": ex_model_3,
        "fc": ex_model_4,
        "dummy_former": dummy_former,
    }

    inp_exs = {
        "cnn1": inp_ex1,
        "cnn2": inp_ex1,
        "cnn3": inp_ex2,
        "fc": inp_ex3,
        "dummy_former": dummy_input_former,
    }

    print(
        "\n[EXAMPLE 7] Multi domain evaluation: evaluate CNN and FC along "
        "Transformer"
    )
    # Inputs auto unpacking lets models take a dictionary input
    # (model(**inputs)). When a model is wrapped, the library logs this info
    # message with logging.getLogger("pteval"):
    # The model [YOUR MODEL NAME IN MODELS DICTIONARY] has been reconstructed.
    evaluate_models(
        models,
        inputs=inp_exs,
        smart_units_format=False,
        inputs_auto_unpacking=True,
    )

    print(
        "\n[EXAMPLE 8] Print an exported Markdown table after the normal table"
    )
    evaluate_models(
        models,
        inputs=inp_exs,
        metrics=["num_par", "size"],
        devices="cpu",
        export_format="markdown",
    )

    print("\n[EXAMPLE 9] Inference time with AMP and CSV export to a file")
    # CPU autocast needs amp_dtype=torch.bfloat16. On CUDA or MPS the default
    # dtype is torch.float16, so you can omit amp_dtype.
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = os.path.join(tmp_dir, "pteval_results.csv")
        evaluate_models(
            models,
            inputs=inp_exs,
            metrics=["num_par", "inf_cpu"],
            devices="cpu",
            frequency_inference=8,
            skip_first_inference=2,
            skip_last_inference=1,
            use_amp=True,
            amp_dtype=torch.bfloat16,
            export_format="csv",
            export_path=csv_path,
        )
        print("Saved the CSV table to", csv_path)


if __name__ == "__main__":
    main()
