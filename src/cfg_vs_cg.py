import numpy as np
import torch
from matplotlib import pyplot as plt
from classifier_free_guidance import cfg_generation, ConditionedRNN
from classifier_guidance import guided_generation
from protgen.models.rnn import RNN
from protgen.models.classifier_rnn import FamilyClassifier
from protgen.data import FAMILIES

if __name__ == "__main__":
    # load models
    rnn_best = torch.load("results/rnn_best.pt")
    rnn_model = RNN(vocab_size=23, emb_dim=rnn_best["emb_dim"], hidden_dim=rnn_best["hidden_dim"], num_layers=rnn_best["num_layers"])
    rnn_model.load_state_dict(rnn_best["state"])
    rnn_model.eval()
    best_clf = FamilyClassifier(rnn_model, n_classes=3)
    best_clf.load_state_dict(torch.load("results/classifier_best.pt")["state"])
    best_clf.eval()
    conditioned_rnn_best = torch.load("results/conditioned_rnn_best.pt")
    conditioned_rnn = ConditionedRNN(vocab_size=23, emb_dim=rnn_best["emb_dim"], hidden_dim=rnn_best["hidden_dim"], num_layers=rnn_best["num_layers"])
    conditioned_rnn.load_state_dict(conditioned_rnn_best["state"])
    conditioned_rnn.eval()

    # test
    lambda_vals = [0.0, 0.5, 1.0, 3.0, 5.0]
    desired_family = 1
    num_samples = 50
    start = torch.tensor([[1]], dtype=torch.long)
    torch.manual_seed(0)

    probs = {"cg": [], "cfg": []}
    for lam in lambda_vals:
        cg_probs, cfg_probs = [], []
        for _ in range(num_samples):
            with torch.no_grad():
                cg_seq = guided_generation(best_clf, lambda_val=lam, desired_family=desired_family, start_amino_acid=start, max_length=129, vocab_size=23)
                cfg_seq = cfg_generation(conditioned_rnn, w_val=lam - 1.0, desired_family=desired_family, start_amino_acid=start, max_length=129, vocab_size=23)
                cg_probs.append(torch.softmax(best_clf(cg_seq, cg_seq.shape[1]), dim=-1)[0, desired_family].item())
                cfg_probs.append(torch.softmax(best_clf(cfg_seq, cfg_seq.shape[1]), dim=-1)[0, desired_family].item())
        probs["cg"].append(cg_probs)
        probs["cfg"].append(cfg_probs)
        print(f"lambda={lam}: CG={np.mean(cg_probs)} CFG={np.mean(cfg_probs)}")

    cg = np.array(probs["cg"])
    cfg = np.array(probs["cfg"])
    n = cg.shape[1]
    plt.figure(figsize=(6, 4))
    plt.errorbar(lambda_vals, cg.mean(1), yerr=1.96 * cg.std(1, ddof=1) / np.sqrt(n), fmt="o-", capsize=4, label="Classifier guidance")
    plt.errorbar(lambda_vals, cfg.mean(1), yerr=1.96 * cfg.std(1, ddof=1) / np.sqrt(n), fmt="s-", capsize=4, label="Classifier free guidance")
    plt.xlabel("Guidance strength $\\lambda$")
    plt.ylabel(f"Predicted {FAMILIES[desired_family]} probability")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("guidance_membership.png", dpi=300)
    plt.close()