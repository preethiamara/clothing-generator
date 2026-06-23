import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np


BATCH_SIZE   = 128
EPOCHS       = 30
LEARNING_RATE = 1e-3
LATENT_DIM   = 32    # size of the compressed representation
                     # (32 numbers describe an entire image!)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")

# Fashion-MNIST class names (10 categories)
CLASS_NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']



# 70,000 grayscale 28x28 images of clothing items
transform = transforms.Compose([
    transforms.ToTensor()   # pixels → [0, 1] float tensor
])

train_dataset = datasets.FashionMNIST(root='./data', train=True,
                                       download=True, transform=transform)
test_dataset  = datasets.FashionMNIST(root='./data', train=False,
                                       download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0)

print(f"Training samples : {len(train_dataset)}")
print(f"Test samples     : {len(test_dataset)}")



def show_samples(loader):
    images, labels = next(iter(loader))
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title(CLASS_NAMES[labels[i].item()], fontsize=9)
        ax.axis('off')
    plt.suptitle("Fashion-MNIST Samples", fontsize=13)
    plt.tight_layout()
    plt.savefig("fashion_samples.png", dpi=150)
    print("Saved fashion_samples.png")

show_samples(train_loader)



class VAE(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=32):
        super(VAE, self).__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.fc_mean    = nn.Linear(hidden_dim, latent_dim)  # μ
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)  # log σ²

  
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()   # output pixels in [0, 1]
        )

    def encode(self, x):
        """Compress image to mean and log variance."""
        h = self.encoder(x)
        return self.fc_mean(h), self.fc_log_var(h)

    def reparameterize(self, mean, log_var):
        """
        THE REPARAMETERIZATION TRICK — a key ML concept.

        We want to sample z ~ N(mean, std) but sampling isn't
        differentiable (can't backprop through random sampling).

        Solution: z = mean + std * epsilon, where epsilon ~ N(0,1)
        Now gradients flow through mean and std, not the sampling.

        This is what allows VAEs to be trained end-to-end.
        """
        std = torch.exp(0.5 * log_var)   # convert log variance → std
        eps = torch.randn_like(std)       # sample noise ~ N(0,1)
        return mean + std * eps           # shift and scale

    def decode(self, z):
        """Reconstruct image from latent vector."""
        return self.decoder(z)

    def forward(self, x):
        # Flatten: (batch, 1, 28, 28) → (batch, 784)
        x_flat = x.view(x.size(0), -1)

        
        mean, log_var = self.encode(x_flat)

        
        z = self.reparameterize(mean, log_var)

       
        x_reconstructed = self.decode(z)

        return x_reconstructed, mean, log_var


model = VAE(latent_dim=LATENT_DIM).to(DEVICE)
total = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {total:,}")


def vae_loss(x_reconstructed, x_original, mean, log_var):
    x_flat = x_original.view(x_original.size(0), -1)

    
    recon_loss = F.binary_cross_entropy(
        x_reconstructed, x_flat, reduction='sum'
    )

    
    # Formula: -0.5 * sum(1 + log_var - mean² - exp(log_var))
    kl_loss = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())

    return recon_loss + kl_loss


optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)



def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for images, _ in loader:           # we don't need labels for VAE
        images = images.to(DEVICE)
        optimizer.zero_grad()
        x_recon, mean, log_var = model(images)
        loss = vae_loss(x_recon, images, mean, log_var)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader.dataset)


def eval_epoch(model, loader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(DEVICE)
            x_recon, mean, log_var = model(images)
            loss = vae_loss(x_recon, images, mean, log_var)
            total_loss += loss.item()
    return total_loss / len(loader.dataset)



train_losses, test_losses = [], []

print("\n--- Training started ---\n")
for epoch in range(1, EPOCHS + 1):
    tr_loss = train_epoch(model, train_loader, optimizer)
    te_loss = eval_epoch(model, test_loader)

    train_losses.append(tr_loss)
    test_losses.append(te_loss)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train loss: {tr_loss:.2f} | Test loss: {te_loss:.2f}")

print("\n--- Training complete ---")
torch.save(model.state_dict(), "vae_best.pth")
print("Model saved to vae_best.pth")



#plot
plt.figure(figsize=(8, 5))
plt.plot(train_losses, label='Train loss')
plt.plot(test_losses,  label='Test loss')
plt.title("VAE Loss over Epochs")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("vae_training_curves.png", dpi=150)
print("Saved vae_training_curves.png")



def show_reconstructions(model, loader, n=8):
    model.eval()
    images, labels = next(iter(loader))
    images = images[:n].to(DEVICE)

    with torch.no_grad():
        x_recon, _, _ = model(images)
        x_recon = x_recon.view(-1, 1, 28, 28).cpu()

    fig, axes = plt.subplots(2, n, figsize=(16, 4))
    for i in range(n):
        axes[0, i].imshow(images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].set_title(CLASS_NAMES[labels[i].item()], fontsize=8)
        axes[0, i].axis('off')
        axes[1, i].imshow(x_recon[i].squeeze(), cmap='gray')
        axes[1, i].set_title("recon", fontsize=8)
        axes[1, i].axis('off')

    axes[0, 0].set_ylabel("Original", fontsize=10)
    axes[1, 0].set_ylabel("Reconstructed", fontsize=10)
    plt.suptitle("VAE Reconstructions", fontsize=13)
    plt.tight_layout()
    plt.savefig("vae_reconstructions.png", dpi=150)
    print("Saved vae_reconstructions.png")

show_reconstructions(model, test_loader)




def generate_images(model, n=16):
    model.eval()
    with torch.no_grad():
        # Sample random latent vectors
        z = torch.randn(n, LATENT_DIM).to(DEVICE)
        # Decode into images
        generated = model.decode(z).view(-1, 1, 28, 28).cpu()

    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(generated[i].squeeze(), cmap='gray')
        ax.axis('off')
    plt.suptitle("VAE Generated Images — Never seen before!", fontsize=13)
    plt.tight_layout()
    plt.savefig("vae_generated.png", dpi=150)
    print("Saved vae_generated.png")

generate_images(model)


def interpolate(model, loader, steps=8):
    model.eval()
    images, labels = next(iter(loader))

    # Pick two different clothing items
    img_a = images[0:1].to(DEVICE)
    img_b = images[1:2].to(DEVICE)

    with torch.no_grad():
        mean_a, _ = model.encode(img_a.view(1, -1))
        mean_b, _ = model.encode(img_b.view(1, -1))

        # Linearly interpolate between the two latent vectors
        interpolated = []
        for alpha in np.linspace(0, 1, steps):
            z = (1 - alpha) * mean_a + alpha * mean_b
            img = model.decode(z).view(1, 28, 28).cpu()
            interpolated.append(img)

    fig, axes = plt.subplots(1, steps, figsize=(18, 3))
    for i, ax in enumerate(axes):
        ax.imshow(interpolated[i].squeeze(), cmap='gray')
        ax.axis('off')
    axes[0].set_title(CLASS_NAMES[labels[0].item()], fontsize=9)
    axes[-1].set_title(CLASS_NAMES[labels[1].item()], fontsize=9)
    plt.suptitle("Latent Space Interpolation — Blending two items", fontsize=13)
    plt.tight_layout()
    plt.savefig("vae_interpolation.png", dpi=150)
    print("Saved vae_interpolation.png")

interpolate(model, test_loader)

print("\nAll done! Files saved:")
print("  fashion_samples.png      — the raw dataset")
print("  vae_training_curves.png  — loss over training")
print("  vae_reconstructions.png  — original vs reconstructed")
print("  vae_generated.png        — brand new generated images")
print("  vae_interpolation.png    — blending two items in latent space")
