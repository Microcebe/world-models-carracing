from tqdm import tqdm
import torch
import time
from pathlib import Path
from Models.VAE import VAE
import dataset


HEADER = (f"{'Epoch':>5} │ {'Train rec':>9} {'KL':>6} {'total':>8} │ "
          f"{'Val rec':>9} {'KL':>6} {'total':>8} │ {'time':>6}")

def train(epochs, model, train_loader, val_loader, optimizer, device):

    best_val = float("inf")
    tqdm.write(HEADER)
    tqdm.write("─" * len(HEADER))

    for epoch in range(epochs) :

        start = time.perf_counter()

        model.train()
        running_recon = 0.0
        running_kl = 0.0
        running_total = 0.0

        progress_bar = tqdm(train_loader, desc=f"Training", leave=False)
        for batch_idx, batch in enumerate(progress_bar):
            data = batch.to(device)
            recon, mu, logvar = model(data)
            total_loss, recon_loss, kl_loss = model.loss(recon, data, mu, logvar)
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            running_recon += recon_loss.item()
            running_kl += kl_loss.item()
            running_total += total_loss.item()

            if batch_idx % 50 == 0:
                progress_bar.set_postfix(rec=f"{running_recon/(batch_idx + 1):.2f}", kl=f"{running_kl/(batch_idx + 1):.2f}")

        n = len(train_loader)
        train_recon, train_kl, train_total = running_recon / n, running_kl / n, running_total / n
        val_recon, val_kl, val_total = evaluate(model, val_loader, device)
        elapsed = time.perf_counter() - start

        marker = ""
        if val_total < best_val:
            best_val = val_total
            marker = " *"
            torch.save(model.state_dict(), "checkpoints/VAE/best.pt")

        tqdm.write(f"{epoch + 1:>5} │ {train_recon:>9.1f} {train_kl:>6.1f} {train_total:>8.1f} │ "
                   f"{val_recon:>9.1f} {val_kl:>6.1f} {val_total:>8.1f} │ {elapsed / 60:>5.1f}m{marker}")

def evaluate(model, val_loader, device):
    model.eval()
    running_recon = 0.0
    running_kl = 0.0
    running_total = 0.0
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validation", leave=False)
        for batch in progress_bar:
            data = batch.to(device)
            
            recon, mu, logvar = model(data)
            total_loss, recon_loss, kl_loss = model.loss(recon, data, mu, logvar)
            
            running_recon += recon_loss.item()
            running_kl += kl_loss.item()
            running_total += total_loss.item()

    n = len(val_loader)
    return running_recon / n, running_kl / n, running_total / n

if __name__ == "__main__" :
    Path("checkpoints/VAE").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    
    train_loader, val_loader = dataset.make_loaders(max_rollouts=50)
    model = VAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    train(2, model, train_loader, val_loader, optimizer, device)


