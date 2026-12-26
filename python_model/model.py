import torch
import torch.nn as nn


class TinyCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3
        )

        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        self.conv2 = nn.Conv2d(
            in_channels=8,
            out_channels=16,
            kernel_size=3
        )

        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(
            in_features=400,
            out_features=10
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.flatten(x)
        x = self.fc(x)

        return x


if __name__ == "__main__":

    model = TinyCNN()

    sample = torch.randn(1, 1, 28, 28)

    output = model(sample)

    print("========== CNN MODEL VERIFICATION ==========")
    print("Input shape  :", sample.shape)
    print("Output shape :", output.shape)

    print("\n========== MODEL PARAMETERS ==========")

    total = sum(p.numel() for p in model.parameters())

    print("Total parameters:", total)

    print("\nCNN MODEL VERIFICATION PASSED")
