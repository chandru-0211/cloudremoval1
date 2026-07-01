import torch
from torch.utils.data import DataLoader

from utils.dataset import CloudDataset
from models.unet_model import get_model

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# DATASET
# =========================
dataset = CloudDataset(
    "data/cloudy",
    "data/clean",
    augment=True
)

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)

# =========================
# MODEL
# =========================
model = get_model().to(device)

# Put model into training mode
model.train()

# =========================
# LOSS & OPTIMIZER
# =========================
criterion = torch.nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# =========================
# EPOCHS
# =========================
epochs = 60

# =========================
# TRAIN LOOP
# =========================
for epoch in range(epochs):

    total_loss = 0.0

    for cloudy, clean in dataloader:

        cloudy = cloudy.to(device)
        clean = clean.to(device)

        optimizer.zero_grad()

        # Forward Pass
        outputs = model(cloudy)

        # IMPORTANT:
        # Do NOT use torch.sigmoid() here.
        # Your demo.py/app.py already applies sigmoid during inference.

        loss = criterion(outputs, clean)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {avg_loss:.6f}"
    )

# =========================
# SAVE MODEL
# =========================
torch.save(
    model.state_dict(),
    "best_model.pth"
)

print("\n=================================")
print("✅ Training Completed Successfully")
print("✅ Model saved as best_model.pth")
print("=================================")