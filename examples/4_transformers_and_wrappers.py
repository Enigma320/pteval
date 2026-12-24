"""
Run pteval with Hugging Face style models and model_wrapper.

This example does not require the transformers package. If transformers is not
installed, a small dict subclass stands in for BatchEncoding.
"""
import torch
import torch.nn as nn

from pteval import evaluate_models, metrics, model_wrapper, tools

try:
    from transformers import BatchEncoding
except ImportError:
    class BatchEncoding(dict):
        """Minimal stand-in for Hugging Face BatchEncoding."""


class DummyTokenizer:
    """Very small tokenizer that turns text into token ids."""

    vocab_size = 32

    def __call__(self, text, max_length=8):
        ids = [min(ord(char) % self.vocab_size, self.vocab_size - 1) for char in text]
        ids = (ids + [0] * max_length)[:max_length]
        mask = [1 if idx > 0 else 0 for idx in ids]
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
        }


class DummyTransformer(nn.Module):
    """Small model with a forward method and a generate method."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 16)
        self.head = nn.Linear(16, 32)

    def forward(self, input_ids, attention_mask=None, labels=None):
        hidden = self.embedding(input_ids)
        return self.head(hidden)

    def generate(self, input_ids, attention_mask=None, max_new_tokens=4):
        batch = input_ids.shape[0]
        return torch.ones(batch, max_new_tokens, dtype=torch.long)


def main() -> None:
    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 1] Wrapper with a tokenizer and call_generate_attr=True")
    wrapped_generate = model_wrapper(
        DummyTransformer().eval(),
        tokenizer=DummyTokenizer(),
        tokenizer_args={"max_length": 6},
        model_args={"max_new_tokens": 5},
        call_generate_attr=True,
        unpack_inputs=True,
    )
    with torch.no_grad():
        output = wrapped_generate("hello pteval")
    print("Generated shape:", tuple(output.shape))
    print(
        "Parameter count:",
        tools.get_count_par(wrapped_generate, fancy_print=False),
    )

    # evaluate_models accepts text input and calls the tokenizer inside the wrapper.
    result = evaluate_models(
        wrapped_generate,
        inputs="hello pteval",
        metrics=[metrics.num_par, metrics.inf_cpu],
        devices="cpu",
        frequency_inference=6,
        skip_first_inference=1,
        skip_last_inference=1,
    )
    print("Result:", result)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 2] Hugging Face style mapping input (BatchEncoding)")
    hf_model = DummyTransformer().eval()
    tokenizer = DummyTokenizer()
    encoded = BatchEncoding(tokenizer("hello pteval", max_length=6))
    print("Input type:", type(encoded).__name__, "keys:", list(encoded.keys()))

    result = evaluate_models(
        hf_model,
        inputs=encoded,
        metrics=[metrics.num_par, metrics.inf_cpu],
        devices="cpu",
        frequency_inference=6,
        skip_first_inference=1,
        skip_last_inference=1,
        inputs_auto_unpacking=True,
    )
    print("Result:", result)

    # -----------------------------------------------------------------------
    print("\n[EXAMPLE 3] model_args merge into mapping inputs")
    wrapped_forward = model_wrapper(
        DummyTransformer().eval(),
        unpack_inputs=True,
        model_args={"attention_mask": torch.ones(1, 6, dtype=torch.long)},
    )
    with torch.no_grad():
        output = wrapped_forward(encoded)
    print("Forward output shape:", tuple(output.shape))

    # model_args values take precedence over keys in the input mapping.
    result = tools.get_count_par(wrapped_forward, fancy_print=False)
    print("Wrapped model parameters:", result)


if __name__ == "__main__":
    main()
