import glob, inspect, os, sys, time
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms

sys.path.insert(0, "python_model")
import model as model_mod

# Auto-detect the nn.Module class and checkpoint
model_cls = [
    c for _, c in inspect.getmembers(model_mod, inspect.isclass)
    if issubclass(c, nn.Module) and c is not nn.Module
][0]
ckpt_list = glob.glob("**/tiny_cnn_best.pth", recursive=True)
assert ckpt_list, "tiny_cnn_best.pth not found!"
ckpt_path = ckpt_list[0]

net = model_cls()
state = torch.load(ckpt_path, map_location="cpu")
if isinstance(state, dict) and "model_state_dict" in state:
    state = state["model_state_dict"]
net.load_state_dict(state)
net.eval()

# Load MNIST test set
ds_raw = datasets.MNIST(root="dataset", train=False, download=False)
to_tensor = transforms.ToTensor()

N = 50
os.makedirs("sim/mnist50", exist_ok=True)
labels = []
inputs = []

for i in range(N):
    img, lbl = ds_raw[i]
    arr = np.array(img, dtype=np.uint8).flatten()
    with open(f"sim/mnist50/img_{i}.hex", "w") as f:
        for px in arr:
            f.write(f"{px:02X}\n")
    labels.append(lbl)
    inputs.append(to_tensor(img).unsqueeze(0))

with open("sim/mnist50/labels.hex", "w") as f:
    for lbl in labels:
        f.write(f"{lbl:X}\n")

# Warmup CPU
with torch.no_grad():
    for _ in range(10):
        _ = net(inputs[0])

# Measure single-image CPU inference latency (averaged over 500 runs)
runs = 500
correct_fp32 = 0
t0 = time.perf_counter()
with torch.no_grad():
    for r in range(runs):
        out = net(inputs[r % N])
        if r < N and out.argmax(dim=1).item() == labels[r]:
            correct_fp32 += 1
t1 = time.perf_counter()

cpu_ms = ((t1 - t0) / runs) * 1000.0
rtl_100mhz_ms = 27511 / 100000.0
speedup = cpu_ms / rtl_100mhz_ms

print("==================================================")
print(f"CPU FP32 Accuracy (50 images) : {correct_fp32}/{N} ({100.0*correct_fp32/N:.2f}%)")
print(f"CPU Single-Image Latency      : {cpu_ms:.4f} ms ({1000.0/cpu_ms:.1f} FPS)")
print(f"RTL Hardware Latency @ 100MHz : {rtl_100mhz_ms:.4f} ms ({1000.0/rtl_100mhz_ms:.1f} FPS)")
print(f"Hardware Speedup vs CPU       : {speedup:.2f}x")
print("==================================================")
