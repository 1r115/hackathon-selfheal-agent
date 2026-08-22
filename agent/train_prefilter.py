"""Train a tiny classical classifier that handles the obvious cases instantly,
so the LLM cascade (Gemma -> Gemini) is only invoked when actually needed.

TF-IDF + logistic regression on a small synthetic dataset of resource-failure
vs. ordinary-code-bug log snippets. This is deliberately not a language
model — the point is that most OOM-style failures are lexically obvious
("CUDA out of memory", "failed to allocate", "insufficient VRAM") and don't
need an LLM at all to classify correctly. Ambiguous cases fall through to
the LLM cascade instead of being forced through this model.

Run once: python agent/train_prefilter.py
"""
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_PATH = os.path.join(os.path.dirname(__file__), "prefilter_model.joblib")

RESOURCE_FAILURE_EXAMPLES = [
    "RuntimeError: CUDA out of memory. Tried to allocate 26.00 GiB.",
    "CUDA error: out of memory",
    "torch.cuda.OutOfMemoryError: CUDA out of memory. GPU has a total capacity of 16.00 GiB",
    "Failed to allocate GPU memory for tensor of shape (4096, 4096)",
    "RuntimeError: NCCL error: out of memory",
    "OOM when allocating tensor with shape[32,3,512,512]",
    "insufficient VRAM to load model checkpoint",
    "cudaMalloc failed: out of memory",
    "GPU out of memory. Reduce batch size or use a larger instance.",
    "RuntimeError: CUDA out of memory. Tried to allocate 40.00 GiB. GPU has a total capacity of 24.00 GiB",
    "ResourceExhaustedError: OOM when allocating tensor",
    "Process has 15.69 GiB memory in use. Of the allocated memory 14.9 GiB is allocated by PyTorch",
    "not enough memory: you tried to allocate 2GB. Buy new RAM!",
    "MemoryError: Unable to allocate 6.00 GiB for an array",
    "CUDA out of memory error while loading model weights",
]

CODE_BUG_EXAMPLES = [
    "TypeError: unsupported operand type(s) for +: 'int' and 'str'",
    "KeyError: 'learning_rate' not found in config dict",
    "ImportError: No module named 'transformers'",
    "AssertionError: expected batch_size > 0",
    "FileNotFoundError: [Errno 2] No such file or directory: 'data.csv'",
    "IndentationError: unexpected indent on line 42",
    "AttributeError: 'NoneType' object has no attribute 'shape'",
    "SyntaxError: invalid syntax",
    "ZeroDivisionError: division by zero",
    "ValueError: could not convert string to float: 'abc'",
    "ModuleNotFoundError: No module named 'numpy'",
    "IndexError: list index out of range",
    "ConnectionError: failed to reach dataset host",
    "PermissionError: [Errno 13] Permission denied: '/data/checkpoint.pt'",
    "NameError: name 'model' is not defined",
]


def train():
    texts = RESOURCE_FAILURE_EXAMPLES + CODE_BUG_EXAMPLES
    labels = [1] * len(RESOURCE_FAILURE_EXAMPLES) + [0] * len(CODE_BUG_EXAMPLES)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipeline.fit(texts, labels)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Trained on {len(texts)} examples, saved to {MODEL_PATH}")

    # sanity check on held-out-style phrasing not seen verbatim in training data
    test_cases = [
        ("RuntimeError: CUDA out of memory. Tried to allocate 8.00 GiB.", 1),
        ("KeyError: 'batch_size'", 0),
        ("torch.OutOfMemoryError: out of memory trying to allocate buffer", 1),
        ("SyntaxError: unexpected EOF while parsing", 0),
    ]
    for text, expected in test_cases:
        pred = pipeline.predict([text])[0]
        proba = pipeline.predict_proba([text])[0][pred]
        status = "OK" if pred == expected else "WRONG"
        print(f"  [{status}] {text[:50]!r} -> {pred} (p={proba:.2f}, expected {expected})")


if __name__ == "__main__":
    train()
