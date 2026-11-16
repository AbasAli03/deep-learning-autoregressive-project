from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score
from torch import nn
import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from protgen.data import ProteinDataset

class ContextWindowDataset(Dataset):
    def __init__(self, dataset, context_size=3):
        self.context_size = context_size
        self.samples = []

        for x, _, _, length in dataset:
            tokens = x[: length + 2].tolist()
            for target_idx in range(length + 1):
                target = int(tokens[target_idx + 1])
                context = tokens[max(0, target_idx - (context_size - 1)): target_idx + 1]
                if len(context) < context_size:
                    context = [0] * (context_size - len(context)) + context
                self.samples.append((context, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        context, target = self.samples[index]
        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)

@torch.no_grad()
def sample(model, dataset, n=500, context_size=3, temperature=1.0, max_len=127):
    PAD, BOS, EOS = 0, 1, 2
    model.eval()
    context = torch.tensor([[PAD] * (context_size - 1) + [BOS]] * n)
    out = []
    finished = torch.zeros(n, dtype=torch.bool)
    for _ in range(max_len + 1):
        logits = model(context) / temperature
        logits[:, [PAD, BOS]] = float("-inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        nxt[finished] = PAD
        out.append(nxt)
        finished |= nxt == EOS
        context = torch.cat([context[:, 1:], nxt[:, None]], dim=1)
        if finished.all():
            break
    out = torch.stack(out, dim=1)
    return [dataset.decode(row) for row in out]

class MLP(nn.Module):
    def __init__(self, vocab_size, context_size=3, emb_dim=16, hidden_dim=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.fc1 = nn.Linear(context_size * emb_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        embedded = self.emb(x)
        flat = embedded.reshape(x.shape[0], -1)
        hidden = torch.tanh(self.fc1(flat))
        return self.fc2(hidden)


if __name__ == "__main__":
    train_data = ProteinDataset("data/train.csv")
    val_data = ProteinDataset("data/val.csv")
    train_ds = ContextWindowDataset(train_data, context_size=3)
    val_ds = ContextWindowDataset(val_data, context_size=3)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)
    model = MLP(vocab_size=train_data.vocab_size, context_size=3, emb_dim=16, hidden_dim=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 20
    losses = []
    train_acc, train_loss = [], []
    valid_acc, valid_loss = [], []
    for epoch in range(epochs):
        # Train
        cur_loss = 0
        model.train()
        for x, target in train_loader:
            optimizer.zero_grad()
            output = model(x)

            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            cur_loss += loss.item()  
        losses.append(cur_loss / len(train_loader))

        model.eval()
        with torch.no_grad():  
            # Evaluate training
            train_preds, train_targs = [], []
            for x, target in train_loader:
                output = model(x)
                preds = torch.max(output, 1)[1]
                
                train_targs += list(target.numpy())
                train_preds += list(preds.data.numpy())
        
            # Evaluate validation
            val_preds, val_targs = [], []
            for x, target in val_loader:
                output = model(x)
                preds = torch.max(output, 1)[1]
                val_targs += list(target.numpy())
                val_preds += list(preds.data.numpy())
            

        train_acc_cur = accuracy_score(train_targs, train_preds)
        valid_acc_cur = accuracy_score(val_targs, val_preds)
        
        train_acc.append(train_acc_cur)
        valid_acc.append(valid_acc_cur)
        
        print("Epoch %2i : Train Loss %f , Train acc %f, Valid acc %f" % (epoch+1, losses[-1], train_acc_cur, valid_acc_cur))

    epoch = np.arange(len(train_acc))
    plt.figure()
    plt.plot(epoch, train_acc, 'r', epoch, valid_acc, 'b')
    plt.legend(['Train Accuracy', 'Validation Accuracy'])
    plt.xlabel('Epoch'), plt.ylabel('Acc')
    plt.savefig("mlp_acc.png")

    # Sample and save for eval/eval.py
    seqs = sample(model, train_data, n=500, context_size=3)
    pd.DataFrame({"sequence": seqs}).to_csv("results/sequences/mlp.csv", index=False)
    print(seqs[:3])

