import os
from matplotlib import pyplot as plt
from torch import nn
import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from protgen.data import ProteinDataset
import copy

class RNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=32, hidden_dim=256,  num_layers=1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = nn.RNN(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h=None):
        out, h = self.rnn(self.emb(x), h)
        return self.fc(out), h

@torch.no_grad()
def sample(model, dataset, n=500, temperature=1.0, max_len=127):
    PAD, BOS, EOS = 0, 1, 2
    model.eval()
    x = torch.full((n, 1), BOS, dtype=torch.long)
    h = None
    out = []
    finished = torch.zeros(n, dtype=torch.bool)

    for _ in range(max_len + 1):
        logits, h = model(x, h)
        logits = logits[:, -1] / temperature
        logits[:, [PAD, BOS]] = float("-inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        nxt[finished] = PAD
        out.append(nxt)
        finished |= nxt == EOS
        x = nxt[:, None]
        if finished.all():
            break

    out = torch.stack(out, dim=1)
    return [dataset.decode(row) for row in out]

def evaluate(model, loader, criterion):
    model.eval()
    correct, total, cur_loss = 0, 0, 0
    with torch.no_grad():
        for x, x_shifted, _, _ in loader:
            output, _ = model(x)
            mask = x_shifted != -1
            loss = criterion(output.reshape(-1, output.size(-1)), x_shifted.reshape(-1))
            cur_loss += loss.item() * mask.sum().item()
            correct += (output.argmax(-1)[mask] == x_shifted[mask]).sum().item()
            total += mask.sum().item()
    return cur_loss / total, correct / total

def train_model(num_layers, emb_dim, lr, hidden_dim=256, epochs=20):
    torch.manual_seed(42)
    np.random.seed(42)
    model = RNN(vocab_size=train_data.vocab_size, emb_dim=emb_dim, hidden_dim=hidden_dim, num_layers=num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    train_losses, val_losses = [], []
    train_acc, valid_acc = [], []
    best_val_loss = float("inf")
    best_model_state = None
    for epoch in range(epochs):
        # Train
        model.train()
        for x, x_shifted, _, _ in train_loader:
            optimizer.zero_grad()
            output, _ = model(x)
            loss = criterion(output.reshape(-1, output.size(-1)), x_shifted.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        
        # Evaluate
        train_loss, train_acc_cur = evaluate(model, train_loader, criterion)
        val_loss, valid_acc_cur = evaluate(model, val_loader, criterion)
        print("Epoch %2i : Train Loss %f , Val Loss %f, Train acc %f, Valid acc %f" % (
            epoch + 1, train_loss, val_loss, train_acc_cur, valid_acc_cur
        ))
        train_losses.append((epoch + 1, train_loss))
        val_losses.append((epoch + 1, val_loss))
        train_acc.append((epoch + 1, train_acc_cur))
        valid_acc.append((epoch + 1, valid_acc_cur))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
    return train_losses, val_losses, train_acc, valid_acc, best_val_loss, best_model_state


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/sequences", exist_ok=True)

    train_data = ProteinDataset("data/train.csv")
    val_data = ProteinDataset("data/val.csv")
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

    # hyperparameter search
    layers_list = [1, 2, 4]
    emb_list = [32]
    lr_list = [1e-3]
    epochs = 20
    best_val_loss = float("inf")
    results = []
    best_results = None
    for num_layers in layers_list:
        for emb_dim in emb_list:
            for lr in lr_list:
                print(f"Training rnn with {num_layers} layers, embedding dim {emb_dim}, learning rate {lr}")
                train_losses, val_losses, train_acc, valid_acc, run_best_val_loss, run_best_model_state = train_model(num_layers, emb_dim, lr, hidden_dim=256, epochs=epochs)
                results.append({"num_layers": num_layers, "emb_dim": emb_dim, "lr": lr, "best_val_loss": run_best_val_loss, "train_losses": train_losses, "val_losses": val_losses, "train_acc": train_acc, "valid_acc": valid_acc})
                if run_best_val_loss < best_val_loss:
                    best_val_loss = run_best_val_loss
                    best_results = results[-1]
                    torch.save({"num_layers": num_layers, "emb_dim": emb_dim, "hidden_dim": 256,"state": run_best_model_state}, "results/rnn_best.pt")
    
    train_losses = best_results["train_losses"]
    val_losses = best_results["val_losses"]
    train_acc = best_results["train_acc"]
    valid_acc = best_results["valid_acc"]

    train_acc_epochs, train_acc_values = zip(*train_acc)
    valid_acc_epochs, valid_acc_values = zip(*valid_acc)
    plt.figure()
    plt.plot(train_acc_epochs, train_acc_values, 'r', valid_acc_epochs, valid_acc_values, 'b')
    plt.legend(['Train Accuracy', 'Validation Accuracy'])
    plt.xlabel('Epoch'), plt.ylabel('Acc')
    plt.savefig("rnn_acc.png")

    train_loss_epochs, train_loss_values = zip(*train_losses)
    val_loss_epochs, val_loss_values = zip(*val_losses)
    plt.figure()
    plt.plot(train_loss_epochs, train_loss_values, 'r', val_loss_epochs, val_loss_values, 'b')
    plt.legend(['Train Loss', 'Validation Loss'])
    plt.xlabel('Epoch'), plt.ylabel('Loss')
    plt.savefig("rnn_loss.png")

    plt.figure()
    layers = [result["num_layers"] for result in results]
    val_losses = [result["best_val_loss"] for result in results]

    plt.plot(layers, val_losses, 'o-')
    plt.xticks([1, 2, 4])
    plt.xlabel("Number of rnn layers")
    plt.ylabel("Best validation Loss")
    plt.title("rnn Hyperparameter Search")
    plt.savefig("rnn_hyperparam_search.png")
    plt.show()

    model = RNN(vocab_size=train_data.vocab_size, emb_dim=best_results["emb_dim"], hidden_dim=256, num_layers=best_results["num_layers"])
    model.load_state_dict(torch.load("results/rnn_tuned_best.pt")["state"])

    # Sample and save for eval/eval.py
    seqs = sample(model, train_data, n=500)
    pd.DataFrame({"sequence": seqs}).to_csv("results/sequences/rnn.csv", index=False)
    print(seqs[:3])