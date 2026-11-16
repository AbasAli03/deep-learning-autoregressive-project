from matplotlib import pyplot as plt
from torch import nn
import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from protgen.data import ProteinDataset


class RNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=32, hidden_dim=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.RNN(emb_dim, hidden_dim, batch_first=True)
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


if __name__ == "__main__":
    train_data = ProteinDataset("data/train.csv")
    val_data = ProteinDataset("data/val.csv")
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)

    model = RNN(vocab_size=train_data.vocab_size, emb_dim=32, hidden_dim=256)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    epochs = 20
    losses, val_losses = [], []
    train_acc, valid_acc = [], []
    for epoch in range(epochs):
        # Train
        cur_loss = 0
        model.train()
        for x, x_shifted, _, _ in train_loader:
            optimizer.zero_grad()
            output, _ = model(x)

            loss = criterion(output.reshape(-1, output.size(-1)), x_shifted.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            cur_loss += loss.item( )
        losses.append(cur_loss / len(train_loader))

        model.eval()
        with torch.no_grad():
            # Evaluate training
            correct, total = 0, 0
            for x, x_shifted, _, _ in train_loader:
                output, _ = model(x)
                mask = x_shifted != -1
                correct += (output.argmax(-1)[mask] == x_shifted[mask]).sum().item()
                total += mask.sum().item()
            train_acc_cur = correct / total

            # Evaluate validation
            correct, total, cur_val_loss = 0, 0, 0
            for x, x_shifted, _, _ in val_loader:
                output, _ = model(x)
                cur_val_loss += criterion(output.reshape(-1, output.size(-1)), x_shifted.reshape(-1)).item()
                mask = x_shifted != -1
                correct += (output.argmax(-1)[mask] == x_shifted[mask]).sum().item()
                total += mask.sum().item()
            valid_acc_cur = correct / total
            val_losses.append(cur_val_loss / len(val_loader))

        train_acc.append(train_acc_cur)
        valid_acc.append(valid_acc_cur)

        print("Epoch %2i : Train Loss %f , Val Loss %f, Train acc %f, Valid acc %f" % (epoch+1, losses[-1], val_losses[-1], train_acc_cur, valid_acc_cur))

    epoch = np.arange(len(train_acc))
    plt.figure()
    plt.plot(epoch, train_acc, 'r', epoch, valid_acc, 'b')
    plt.legend(['Train Accuracy', 'Validation Accuracy'])
    plt.xlabel('Epoch'), plt.ylabel('Acc')
    plt.savefig("rnn_acc.png")

    # Sample and save for eval/eval.py
    seqs = sample(model, train_data, n=500)
    pd.DataFrame({"sequence": seqs}).to_csv("results/sequences/rnn.csv", index=False)
    print(seqs[:3])