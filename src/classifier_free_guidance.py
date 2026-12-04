import os
from matplotlib import pyplot as plt
import numpy as np
from torch import nn
from protgen.models.rnn import RNN, evaluate
import torch
from protgen.models.classifier_rnn import FamilyClassifier
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader
from protgen.data import AA, FAMILIES
from random import uniform
import copy

class ConditionedRNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=32, hidden_dim=256,  num_layers=1, p_drop=0.15):
        super().__init__()
        self.label_emb = nn.Embedding(len(FAMILIES) + 1, emb_dim)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = nn.RNN(emb_dim*2, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.p_drop = p_drop

    def forward(self, x, y, h=None):
        if self.training:
            mask = torch.rand(y.shape[0]) < self.p_drop
            y = torch.where(mask, 3, y)

        x_emb = self.emb(x)
        label_emb = self.label_emb(y).unsqueeze(1).expand(-1, x_emb.size(1), -1)
        combined_emb = torch.cat((x_emb, label_emb), dim=-1)
        out, h = self.rnn(combined_emb, h)
        return self.fc(out), h

@torch.no_grad()
def cfg_generation(model, w_val, desired_family, start_amino_acid, max_length=129, vocab_size=23):
    PAD, BOS, EOS = 0, 1, 2
    sequence = start_amino_acid
    conditional_labels = torch.full(
        (sequence.size(0),), desired_family, dtype=torch.long, device=sequence.device
    )
    unconditional_labels = torch.full_like(conditional_labels, len(FAMILIES))
 
    for _ in range(max_length):
        logits, _ = model(sequence, conditional_labels)
        log_py = torch.log_softmax(logits[:, -1, :], dim=-1)

        unconditional_logits, _ = model(sequence, unconditional_labels)
        log_pn = torch.log_softmax(unconditional_logits[:, -1, :], dim=-1)
        score = (1+w_val)*log_py - w_val * log_pn
        score[:, [PAD, BOS]] = float("-inf")
        next_amino_acid = torch.multinomial(torch.softmax(score, dim=-1), 1).squeeze(-1)
        sequence = torch.cat((sequence, next_amino_acid.unsqueeze(1)), dim=1)
        
        if next_amino_acid.item() == EOS:
            break
    return sequence

def evaluate(model, loader, criterion):
    model.eval()
    correct, total, cur_loss = 0, 0, 0
    with torch.no_grad():
        for x, x_shifted, y, _ in loader:
            output, _ = model(x, y)
            mask = x_shifted != -1
            loss = criterion(output.reshape(-1, output.size(-1)), x_shifted.reshape(-1))
            cur_loss += loss.item() * mask.sum().item()
            correct += (output.argmax(-1)[mask] == x_shifted[mask]).sum().item()
            total += mask.sum().item()
    return cur_loss / total, correct / total

def train_model(model,lr=1e-3, epochs=20):
    torch.manual_seed(42)
    np.random.seed(42)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    train_losses, val_losses = [], []
    train_acc, valid_acc = [], []
    best_val_loss = float("inf")
    best_model_state = None
    for epoch in range(epochs):
        # Train
        model.train()
        for x, x_shifted, y, _ in train_loader:
            optimizer.zero_grad()
            output, _ = model(x, y)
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
    rnn_best = torch.load("results/rnn_best.pt")
    conditioned_rnn = ConditionedRNN(vocab_size=23, emb_dim=rnn_best["emb_dim"], hidden_dim=rnn_best["hidden_dim"], num_layers=rnn_best["num_layers"])

    train_losses, val_losses, train_acc, valid_acc, best_val_loss, best_model_state = train_model(conditioned_rnn, lr=1e-3, epochs=20)
    torch.save({"state": best_model_state}, "results/conditioned_rnn_best.pt")
    train_loss_epochs, train_loss_values = zip(*train_losses)
    val_loss_epochs, val_loss_values = zip(*val_losses)
    
    plt.figure()
    plt.plot(train_loss_epochs, train_loss_values, "r", val_loss_epochs, val_loss_values, "b")
    plt.legend(["Train Loss", "Validation Loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("conditioned_rnn_loss.png")
    plt.close()

    train_acc_epochs, train_acc_values = zip(*train_acc)
    valid_acc_epochs, valid_acc_values = zip(*valid_acc)
    plt.figure()
    plt.plot(train_acc_epochs, train_acc_values, "r", valid_acc_epochs, valid_acc_values, "b")
    plt.legend(["Train Accuracy", "Validation Accuracy"])
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig("conditioned_rnn_acc.png")
    plt.close()


    