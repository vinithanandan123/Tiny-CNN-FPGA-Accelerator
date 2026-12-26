import sys
import json
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "python_model"))

from model import TinyCNN

EXPORT = PROJECT_ROOT / "python_model/export"
WEIGHTS = EXPORT / "weights"

DEVICE = torch.device("cpu")
BATCH_SIZE = 128

print("========== INT8 INTEGER INFERENCE VALIDATION ==========")

# --------------------------------------------------
# Load original trained model
# --------------------------------------------------

model = TinyCNN().to(DEVICE)

checkpoint = PROJECT_ROOT / "python_model/checkpoints/tiny_cnn_best.pth"

model.load_state_dict(
    torch.load(checkpoint, map_location=DEVICE)
)

model.eval()

print("[PASS] Trained CNN checkpoint loaded.")

# --------------------------------------------------
# Load quantization metadata
# --------------------------------------------------

with open(EXPORT / "quantization_metadata.json") as f:
    metadata = json.load(f)

scales = metadata["activation_scales"]

# --------------------------------------------------
# Read signed hexadecimal parameters
# --------------------------------------------------

def read_signed_hex(filename, bits):
    values = []

    for line in filename.read_text().splitlines():
        value = int(line.strip(), 16)

        if value >= (1 << (bits - 1)):
            value -= (1 << bits)

        values.append(value)

    return np.asarray(values, dtype=np.int32)


def load_layer(name):
    weight = read_signed_hex(
        WEIGHTS / f"{name}_weight.hex", 8
    )

    bias = read_signed_hex(
        WEIGHTS / f"{name}_bias.hex", 32
    )

    shape = metadata["layers"][name]["weight_shape"]

    weight = weight.reshape(shape)

    return weight, bias


w1, b1 = load_layer("conv1")
w2, b2 = load_layer("conv2")
wf, bf = load_layer("fc")

print("[PASS] INT8 weights and INT32 biases loaded.")

# --------------------------------------------------
# Integer convolution
# --------------------------------------------------

def integer_conv(x, weight, bias, input_scale,
                 weight_scale, output_scale):

    n, channels, height, width = x.shape
    out_channels, _, kh, kw = weight.shape

    windows = np.lib.stride_tricks.sliding_window_view(
        x, (kh, kw), axis=(2, 3)
    )

    windows = windows.transpose(0, 2, 3, 1, 4, 5)

    columns = windows.reshape(
        -1, channels * kh * kw
    ).astype(np.int32)

    matrix = weight.reshape(
        out_channels, -1
    ).T.astype(np.int32)

    # UINT8 activation x signed INT8 weight
    accumulator = columns @ matrix

    accumulator += bias.reshape(1, -1)

    ratio = (
        input_scale * weight_scale / output_scale
    )

    # Requantize, apply ReLU and saturate to UINT8
    output = np.rint(
        accumulator.astype(np.float64) * ratio
    )

    output = np.clip(output, 0, 255).astype(np.uint8)

    oh = height - kh + 1
    ow = width - kw + 1

    return output.reshape(
        n, oh, ow, out_channels
    ).transpose(0, 3, 1, 2)


# --------------------------------------------------
# 2x2 max pooling
# --------------------------------------------------

def integer_maxpool(x):

    n, c, h, w = x.shape

    h2 = h // 2
    w2 = w // 2

    x = x[:, :, :h2 * 2, :w2 * 2]

    x = x.reshape(n, c, h2, 2, w2, 2)

    return x.max(axis=(3, 5))


# --------------------------------------------------
# Integer dense layer
# --------------------------------------------------

def integer_dense(x):

    accumulator = (
        x.astype(np.int32) @ wf.astype(np.int32).T
    )

    accumulator += bf.reshape(1, -1)

    return accumulator


# --------------------------------------------------
# MNIST test dataset
# --------------------------------------------------

test_dataset = datasets.MNIST(
    root=str(PROJECT_ROOT / "dataset"),
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

float_correct = 0
int_correct = 0
agreement = 0
total = 0

print("Running test dataset...")

# --------------------------------------------------
# Inference comparison
# --------------------------------------------------

with torch.no_grad():

    for images, labels in loader:

        # Original floating-point CNN
        float_scores = model(images)
        float_predictions = float_scores.argmax(dim=1)

        float_correct += (
            float_predictions == labels
        ).sum().item()

        # Convert normalized MNIST pixels to UINT8
        x = np.rint(
            images.numpy() * 255.0
        ).clip(0, 255).astype(np.uint8)

        # Conv1 -> ReLU -> Pool1
        x = integer_conv(
            x,
            w1,
            b1,
            metadata["input_scale"],
            metadata["layers"]["conv1"]["weight_scale"],
            scales["pool1"]
        )

        x = integer_maxpool(x)

        # Conv2 -> ReLU -> Pool2
        x = integer_conv(
            x,
            w2,
            b2,
            scales["pool1"],
            metadata["layers"]["conv2"]["weight_scale"],
            scales["pool2"]
        )

        x = integer_maxpool(x)

        # Flatten -> FC
        x = x.reshape(x.shape[0], -1)

        scores = integer_dense(x)

        int_predictions = scores.argmax(axis=1)

        labels_np = labels.numpy()
        float_predictions_np = float_predictions.numpy()

        int_correct += np.sum(
            int_predictions == labels_np
        )

        agreement += np.sum(
            int_predictions == float_predictions_np
        )

        total += len(labels_np)

        if total % 1000 == 0:
            print(f"Processed {total}/{len(test_dataset)} images")

# --------------------------------------------------
# Final report
# --------------------------------------------------

float_accuracy = 100.0 * float_correct / total
int_accuracy = 100.0 * int_correct / total
agreement_accuracy = 100.0 * agreement / total

print("\n========== FINAL RESULTS ==========")

print(f"Floating-point accuracy : {float_accuracy:.2f}%")
print(f"Quantized INT8 accuracy : {int_accuracy:.2f}%")
print(f"Prediction agreement    : {agreement_accuracy:.2f}%")

print(f"\nTotal test images       : {total}")
print(f"Float correct           : {float_correct}")
print(f"INT8 correct            : {int_correct}")

print("\n========== VALIDATION COMPLETE ==========")
