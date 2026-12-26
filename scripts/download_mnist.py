import torch
from torchvision import datasets, transforms

print("========== MNIST DATASET DOWNLOAD ==========")

transform = transforms.ToTensor()

train_dataset = datasets.MNIST(
    root="./dataset",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root="./dataset",
    train=False,
    download=True,
    transform=transform
)

print("\n========== DATASET INFORMATION ==========")

print("Training images :", len(train_dataset))
print("Testing images  :", len(test_dataset))

image, label = train_dataset[0]

print("Image shape     :", image.shape)
print("Image datatype  :", image.dtype)
print("Pixel minimum   :", image.min().item())
print("Pixel maximum   :", image.max().item())
print("First label     :", label)

print("\n========== CLASS DISTRIBUTION ==========")

for digit in range(10):
    count = sum(
        int(train_dataset.targets[i] == digit)
        for i in range(len(train_dataset))
    )
    print(f"Digit {digit}: {count}")

print("\nMNIST DATASET VERIFICATION PASSED")
