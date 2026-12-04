from matplotlib import pyplot as plt
import numpy as np
from protgen.models.rnn import RNN
import torch
from protgen.models.classifier_rnn import FamilyClassifier
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader
from protgen.data import AA, FAMILIES

@torch.no_grad()
def guided_generation(model, lambda_val, desired_family, start_amino_acid, max_length=129, vocab_size=23):
    PAD, BOS, EOS = 0, 1, 2
    sequence = start_amino_acid
    vocab = torch.arange(vocab_size)
 
    for _ in range(max_length):
        logits, _ = model.backbone(sequence)
        log_pg = torch.log_softmax(logits[:, -1, :], dim=-1)
        
        all_sequences = []
        for amino in vocab:
            all_sequences.append(torch.cat([sequence[0], amino.unsqueeze(0)]))
        all_sequences = torch.stack(all_sequences)

        log_pc = torch.log_softmax(model(all_sequences, all_sequences.shape[1]), dim=-1)        
        score = log_pg + lambda_val * log_pc[:, desired_family]
        score[:, [PAD, BOS]] = float("-inf")
        next_amino_acid = torch.multinomial(torch.softmax(score, dim=-1), 1).squeeze(-1)
        sequence = torch.cat((sequence, next_amino_acid.unsqueeze(1)), dim=1)
        
        if next_amino_acid.item() == EOS:
            break
    return sequence

if __name__ == "__main__":
    # load best rnn and classifier
    rnn_best = torch.load("results/rnn_best.pt")
    rnn_model = RNN(vocab_size=23, emb_dim=rnn_best["emb_dim"], hidden_dim=rnn_best["hidden_dim"], num_layers=rnn_best["num_layers"])
    rnn_model.load_state_dict(rnn_best["state"])
    rnn_model.eval()

    best_clf = FamilyClassifier(rnn_model, n_classes=3)
    best_clf.load_state_dict(torch.load("results/classifier_best.pt")["state"])
    best_clf.eval()

    # varying lambda
    lambda_vals = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    desired_family = 1
    results = []
    num_samples = 20
    for lambda_val in lambda_vals:
        family_probs = []
        for _ in range(num_samples):

            sequence = guided_generation(best_clf, lambda_val=lambda_val, desired_family=desired_family, start_amino_acid=torch.tensor([[1]]), max_length=129, vocab_size=23)
            with torch.no_grad():
                logits = best_clf(sequence, sequence.shape[1])
                probabilities = torch.softmax(logits, dim=-1)
            
            family_prob = probabilities[0, desired_family].item()
            family_probs.append(family_prob)
            
        mean_prob = np.mean(family_probs)
        std_prob = np.std(family_probs)
        results.append((lambda_val, mean_prob, std_prob))

    # Results
    means = [r[1] for r in results]
    stds = [r[2] for r in results]

    # Plot
    plt.figure(figsize=(8, 5))
    plt.errorbar(lambda_vals, means, yerr=stds, fmt='o-', capsize=5, linewidth=2, markersize=7, label="Desired family probability")
    plt.xlabel(r"Guidance strength ($\lambda$)")
    plt.ylabel("Predicted family probability")
    plt.title(f"Classifier-guided generation: {FAMILIES[desired_family]}")
    plt.xticks(lambda_vals)
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("classifier_rnn_guided_generation.png", dpi=300)
    plt.show()
    plt.close()