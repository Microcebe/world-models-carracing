from dataset import make_loaders
import torch


def encode_datasets(path, model):
    val, train = make_loaders()

    model.eval()

    with torch.no_grad():
        for i, train_batch, val_batch in enumerate((train, val)):
            train_mu, _ = model(train_batch)
            val_mu, _ = model(val_batch)

            # TODO : implement saving to npz

