import json
import torch
import numpy as np

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "python_model"))

from model import TinyCNN

print("========== INT8 QUANTIZATION ==========")

DEVICE = torch.device("cpu")
CHECKPOINT = "python_model/checkpoints/tiny_cnn_best.pth"
OUTPUT_DIR = "python_model/export"

# Load trained model
model = TinyCNN().to(DEVICE)
model.load_state_dict(
    torch.load(CHECKPOINT, map_location=DEVICE)
)
model.eval()

print("Best CNN checkpoint loaded.")

# Calibration dataset
dataset = datasets.MNIST(
    root="./dataset",
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

calibration_dataset = Subset(dataset, range(4096))

loader = DataLoader(
    calibration_dataset,
    batch_size=128,
    shuffle=False
)

# Collect activation ranges after pooling
activation_max = {
    "pool1": 0.0,
    "pool2": 0.0
}

def pool1_hook(module, inputs, output):
    activation_max["pool1"] = max(
        activation_max["pool1"],
        output.detach().abs().max().item()
    )

def pool2_hook(module, inputs, output):
    activation_max["pool2"] = max(
        activation_max["pool2"],
        output.detach().abs().max().item()
    )

h1 = model.pool1.register_forward_hook(pool1_hook)
h2 = model.pool2.register_forward_hook(pool2_hook)

print("Calibrating activation ranges...")

with torch.no_grad():
    for images, _ in loader:
        model(images)

h1.remove()
h2.remove()

# Input and activation scales
input_scale = 1.0 / 255.0

pool1_scale = max(activation_max["pool1"] / 255.0, 1e-12)
pool2_scale = max(activation_max["pool2"] / 255.0, 1e-12)

# Export helpers
def quantize_weight(weight):
    weight = weight.detach().cpu().numpy()

    maximum = float(np.max(np.abs(weight)))
    scale = max(maximum / 127.0, 1e-12)

    quantized = np.clip(
        np.rint(weight / scale),
        -127,
        127
    ).astype(np.int8)

    return quantized, scale


def quantize_bias(bias, accumulator_scale):
    bias = bias.detach().cpu().numpy()

    quantized = np.rint(
        bias / accumulator_scale
    )

    quantized = np.clip(
        quantized,
        -2147483648,
        2147483647
    ).astype(np.int32)

    return quantized


def save_hex(filename, values, bits):
    flat = values.reshape(-1)

    mask = (1 << bits) - 1
    digits = bits // 4

    with open(filename, "w") as file:
        for value in flat:
            file.write(
                f"{int(value) & mask:0{digits}X}\n"
            )


layers = {
    "conv1": {
        "weight": model.conv1.weight,
        "bias": model.conv1.bias,
        "input_scale": input_scale
    },
    "conv2": {
        "weight": model.conv2.weight,
        "bias": model.conv2.bias,
        "input_scale": pool1_scale
    },
    "fc": {
        "weight": model.fc.weight,
        "bias": model.fc.bias,
        "input_scale": pool2_scale
    }
}

metadata = {
    "format": "INT8 weights, UINT8 activations, INT32 bias and accumulation",
    "calibration_images": 4096,
    "input_scale": input_scale,
    "activation_scales": {
        "pool1": pool1_scale,
        "pool2": pool2_scale
    },
    "layers": {}
}

for name, layer in layers.items():

    qweight, weight_scale = quantize_weight(
        layer["weight"]
    )

    accumulator_scale = (
        layer["input_scale"] * weight_scale
    )

    qbias = quantize_bias(
        layer["bias"],
        accumulator_scale
    )

    save_hex(
        f"{OUTPUT_DIR}/weights/{name}_weight.hex",
        qweight,
        8
    )

    save_hex(
        f"{OUTPUT_DIR}/weights/{name}_bias.hex",
        qbias,
        32
    )

    metadata["layers"][name] = {
        "weight_shape": list(qweight.shape),
        "weight_scale": weight_scale,
        "input_scale": layer["input_scale"],
        "bias_accumulator_scale": accumulator_scale,
        "weight_count": int(qweight.size),
        "bias_count": int(qbias.size)
    }

    print(f"\n{name.upper()}")
    print("Weight shape :", qweight.shape)
    print("Weight range :", int(qweight.min()), "to", int(qweight.max()))
    print("Weight scale :", weight_scale)
    print("Bias count   :", len(qbias))

with open(
    f"{OUTPUT_DIR}/quantization_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\n========== EXPORT COMPLETE ==========")
print("Quantized weights and biases exported.")
print("Metadata saved.")
print("INT8 QUANTIZATION EXPORT PASSED")
