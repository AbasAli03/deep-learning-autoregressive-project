import os
import random 
from random import uniform
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt
from protgen.data import ProteinDataset
from protgen.models.rnn import RNN
import copy

class FamilyClassifier(nn.Module):
    def __init__(self, rnn_model, n_classes=3):
        super().__init__()
        self.backbone = rnn_model
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        # self.head = nn.Linear(rnn_model.rnn.hidden_size, n_classes)
        self.head = nn.Sequential(nn.Linear(rnn_model.rnn.hidden_size, 256), 
                                  nn.ReLU(),
                                  nn.Linear(256, n_classes))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, x):
        with torch.no_grad():
            h_all, _ = self.backbone.rnn(self.backbone.emb(x))
        return h_all

    def forward(self, x, n_visible):
        h_all = self.features(x)
        n_visible = torch.as_tensor(n_visible, device=x.device)
        if n_visible.ndim == 0:
            n_visible = n_visible.expand(x.size(0))

        batch = torch.arange(x.size(0), device=x.device)
        last_hidden = h_all[batch, n_visible.long() - 1]
        return self.head(last_hidden)

prefix_sampling_strategy = [0.1, 0.25, 0.5, 0.75, 1.0]
min_fraction_grid = [1.0, 0.5, 0.1]

def noisy_sampler(x, min_fraction=0.1):
    for sequence in x:
        fraction = random.uniform(min_fraction, 1.0)
        true_len = int((sequence != 0).sum())
        length = max(1, int(true_len * fraction))
        sequence[length:] = 0

def evaluate_prefixes(model, loader, criterion, fractions=prefix_sampling_strategy):
    model.eval()
    stats = {f: [0.0, 0, 0] for f in fractions}
    with torch.no_grad():
        for x, _, y, _ in loader:
            h_all = model.features(x)
            true_len = (x != 0).sum(dim=1)
            batch = torch.arange(x.size(0), device=x.device)
            mask = y != -1
            n = mask.sum().item()
            for f in fractions:
                n_vis = (true_len.float() * f).long().clamp(min=1)
                out = model.head(h_all[batch, n_vis - 1])
                stats[f][0] += criterion(out, y).item() * n
                stats[f][1] += (out.argmax(-1)[mask] == y[mask]).sum().item()
                stats[f][2] += n
    acc_list = [stats[f][1] / stats[f][2] for f in fractions]
    losses   = [stats[f][0] / stats[f][2] for f in fractions]
    return float(np.mean(losses)), float(np.mean(acc_list)), dict(zip(fractions, acc_list))

def evaluate(model, loader, criterion, fraction=1.0):
    model.eval()
    correct, total, cur_loss = 0, 0, 0
    with torch.no_grad():
        for x, x_shifted, y, _ in loader:
            n_visible = (x != 0).sum(dim=1)
            output = model(x, n_visible=n_visible)
            mask = y != -1
            loss = criterion(output, y)
            cur_loss += loss.item() * mask.sum().item()
            correct += (output.argmax(-1)[mask] == y[mask]).sum().item()
            total += mask.sum().item()
    return cur_loss / total, correct / total

def train_model(pretrained_rnn, train_loader, val_loader, min_fraction=0.1, lr=1e-3, epochs=20):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    family_classifier = FamilyClassifier(pretrained_rnn, n_classes=3)
    optimizer = torch.optim.Adam(family_classifier.head.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    train_losses, val_losses = [], []
    train_acc, valid_acc = [], []
    per_f_history = []
    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(epochs):
        # Train
        family_classifier.train()
        for x, x_shifted, y, y_shifted in train_loader:
            noisy_sampler(x, min_fraction=min_fraction)
            optimizer.zero_grad()
            output = family_classifier(x, n_visible=(x != 0).sum(dim=1))
            loss = criterion(output, y)
            loss.backward()
            nn.utils.clip_grad_norm_(family_classifier.parameters(), 1.0)
            optimizer.step()
        
        # Evaluate
        train_loss, train_acc_cur, val_per_f = evaluate_prefixes(family_classifier, train_loader, criterion)
        val_loss, valid_acc_cur, val_per_f = evaluate_prefixes(family_classifier, val_loader, criterion)

        print("Epoch %2i : Train Loss %f , Val Loss %f, Train acc %f, Valid acc %f" % (
            epoch + 1, train_loss, val_loss, train_acc_cur, valid_acc_cur
        ))
        train_losses.append((epoch + 1, train_loss))
        val_losses.append((epoch + 1, val_loss))
        train_acc.append((epoch + 1, train_acc_cur))
        valid_acc.append((epoch + 1, valid_acc_cur))
        per_f_history.append((epoch + 1, val_per_f))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(family_classifier.state_dict())
    return train_losses, val_losses, train_acc, valid_acc, best_val_loss, best_model_state, per_f_history

def run_test():
    # load best rnn and classifier
    rnn_best = torch.load("results/rnn_best.pt")
    rnn_model = RNN(vocab_size=23, emb_dim=rnn_best["emb_dim"], hidden_dim=rnn_best["hidden_dim"], num_layers=rnn_best["num_layers"])
    rnn_model.load_state_dict(rnn_best["state"])
    rnn_model.eval()

    test_data = ProteinDataset("data/test.csv")
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    best_clf = FamilyClassifier(rnn_model, n_classes=3)
    best_clf.load_state_dict(torch.load("results/classifier_best.pt")["state"])
    best_clf.eval()

    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    _, _, test_per_f = evaluate_prefixes(best_clf, test_loader, criterion)

    plt.figure()
    plt.plot(min_fraction_grid, [test_per_f[f] for f in min_fraction_grid], marker="o")
    plt.xlabel("Visible fraction of sequence")
    plt.ylabel("Test accuracy")
    plt.title("Test accuracy on clean and partial sequences")
    plt.savefig("classifier_rnn_test_accuracy.png")
    plt.close()

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/sequences", exist_ok=True)

    train_data = ProteinDataset("data/train.csv")
    val_data = ProteinDataset("data/val.csv")
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False)
   
    # Load rnn model
    rnn_best = torch.load("results/rnn_best.pt")
    rnn_model = RNN(vocab_size=23, emb_dim=rnn_best["emb_dim"], hidden_dim=rnn_best["hidden_dim"], num_layers=rnn_best["num_layers"])

    rnn_model.load_state_dict(rnn_best["state"])
    rnn_model.eval()
    
    lr_list = [1e-3]
    epochs = 20
    best_val_loss = float("inf")
    results = []
    best_results = None
    
    # train model
    for lr in lr_list:
        for min_fraction in min_fraction_grid:
            print(f"Training classifier with learning rate {lr} and min_fraction {min_fraction}")
            train_losses, val_losses, train_acc, valid_acc, run_best_val_loss, run_best_model_state, per_f_history = train_model(rnn_model, train_loader, val_loader, min_fraction=min_fraction, lr=lr, epochs=epochs)
            results.append({"lr": lr, "min_fraction": min_fraction, "best_val_loss": run_best_val_loss, "train_losses": train_losses, "val_losses": val_losses, "train_acc": train_acc, "valid_acc": valid_acc, "per_f_history": per_f_history})
            results[-1]["state"] = run_best_model_state
            if run_best_val_loss < best_val_loss:
                best_val_loss = run_best_val_loss
                best_results = results[-1]
                torch.save({"state": run_best_model_state}, "results/classifier_best.pt")
    # test on unseen data 
    run_test()

    train_acc_epochs, train_acc_values = zip(*best_results["train_acc"])
    valid_acc_epochs, valid_acc_values = zip(*best_results["valid_acc"])
    plt.figure()
    plt.plot(train_acc_epochs, train_acc_values, "r", valid_acc_epochs, valid_acc_values, "b")
    plt.legend(["Train Accuracy", "Validation Accuracy"])
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Classifier Accuracy (Best Configuration)")
    plt.savefig("classifier_rnn_accuracy.png")
    plt.close()

    train_loss_epochs, train_loss_values = zip(*best_results["train_losses"])
    val_loss_epochs, val_loss_values = zip(*best_results["val_losses"])
    plt.figure()
    plt.plot(train_loss_epochs, train_loss_values, "r", val_loss_epochs, val_loss_values, "b")
    plt.legend(["Train Loss", "Validation Loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Classifier Loss (Best Configuration)")
    plt.savefig("classifier_rnn_loss.png")
    plt.close()

    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    fractions = [0.1, 0.25, 0.5, 0.75, 1.0]

    plt.figure()
    for r in results:
        if r["lr"] != best_results["lr"]:
            continue
        clf = FamilyClassifier(rnn_model, n_classes=3)
        clf.load_state_dict(r["state"])
        _, _, per_f = evaluate_prefixes(clf, val_loader, criterion, fractions)
        plt.plot(fractions, [per_f[f] for f in fractions], marker="o",label=f"min_fraction={r['min_fraction']}")
    plt.xlabel("Visible fraction of sequence")
    plt.ylabel("Validation accuracy")
    plt.title("Accuracy vs prefix length")
    plt.legend()
    plt.savefig("classifier_rnn_prefix_accuracy.png")
    plt.close()