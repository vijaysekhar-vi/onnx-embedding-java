from pathlib import Path

import json
import numpy as np
import onnxruntime as ort

from transformers import AutoTokenizer


BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_DIR = BASE_DIR / "models" / "minilm"

MODEL_PATH = MODEL_DIR / "model.onnx"

JAVA_VECTOR_PATH = (
    BASE_DIR / "output" / "single_embedding.json"
)


# Load the official tokenizer configuration
tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
)


# Initialize ONNX Runtime
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)


text = input("Enter the same text used in Java: ")


# Tokenize
encoded = tokenizer(
    text,
    truncation=True,
    max_length=256,
    padding=False,
    return_tensors="np"
)


print("\nTokens:")

print(
    tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0]
    )
)


print("\nInput IDs:")

print(encoded["input_ids"])


# Prepare ONNX inputs
input_names = {
    item.name
    for item in session.get_inputs()
}

inputs = {
    name: np.asarray(value, dtype=np.int64)
    for name, value in encoded.items()
    if name in input_names
}


# Execute inference
token_embeddings = session.run(
    ["last_hidden_state"],
    inputs
)[0]


# Mean pooling
attention_mask = encoded[
    "attention_mask"
][..., None]


masked_embeddings = (
    token_embeddings * attention_mask
)


sentence_embedding = (
    masked_embeddings.sum(axis=1)
    /
    np.maximum(
        attention_mask.sum(axis=1),
        1e-9
    )
)


# L2 normalization
sentence_embedding = (
    sentence_embedding
    /
    np.maximum(
        np.linalg.norm(
            sentence_embedding,
            axis=1,
            keepdims=True
        ),
        1e-12
    )
)


python_vector = sentence_embedding[0]


print("\nEmbedding dimensions:")

print(len(python_vector))


print("\nPython embedding:")

print(python_vector)


print("\nVector magnitude:")

print(np.linalg.norm(python_vector))


# Save Python vector
output_path = (
    BASE_DIR / "output" / "python_embedding.json"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(output_path, "w") as file:

    json.dump(
        python_vector.tolist(),
        file
    )


# Compare Java and Python embeddings
if JAVA_VECTOR_PATH.exists():

    with open(JAVA_VECTOR_PATH) as file:

        java_vector = np.array(
            json.load(file),
            dtype=np.float32
        )

    if java_vector.shape != python_vector.shape:

        raise ValueError(
            "Embedding dimensions do not match"
        )

    similarity = np.dot(
        java_vector,
        python_vector
    ) / (
        np.linalg.norm(java_vector)
        *
        np.linalg.norm(python_vector)
    )

    max_difference = np.max(
        np.abs(
            java_vector - python_vector
        )
    )

    print("\n===== VALIDATION RESULTS =====")

    print("Cosine similarity:", similarity)

    print("Maximum absolute difference:",
          max_difference)

    if (
        similarity >= 0.9999
        and max_difference <= 0.0001
    ):

        print("VALIDATION PASSED")

    else:

        print("VALIDATION FAILED")

        print(
            "Check tokenizer IDs, model version, "
            "pooling and normalization."
        )