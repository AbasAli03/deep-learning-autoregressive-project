# Autoregressive models of protein sequences

A 02456 Deep Learning project. You build autoregressive sequence models - an MLP with a fixed
context, an RNN / LSTM / GRU, a transformer - on one frozen train/validation/test split of three
protein families, and then measure what they generate.

The repository mainly provides:

- **the data and a dataset class** (`data/`, `src/protgen/data/`), so every model is fitted and
  compared on the same split and the same tokenisation;
- **an evaluation pipeline** (`eval/`, `src/protgen/metrics/`), so "the samples look like
  proteins" becomes a number you can put in a table.

The model implementations are in `src/protgen/models/`:
- `mlp.py` implements the context window MLP, training, evaluation and sampling.
- `rnn.py` implements the autoregressive RNN, training, evaluation and sampling.
- `classifier_rnn.py` implements a family classifier using the RNN as its backbone.

The guidance experiments are in `src/`:
- `classifier_guidance.py` generates sequences using classifier guidance.
- `classifier_free_guidance.py` trains a family conditioned RNN and generates sequences using classifier-free guidance.
- `cfg_vs_cg.py` compares the two guidance methods by measuring generated sequences predicted family probabilities.

```
data/              train.csv, val.csv, test.csv - the frozen split, `sequence,family`
src/protgen/
  data/            ProteinDataset, the vocabulary and the family ids
  models/          empty: your architectures
  metrics/         the measurements eval/ is built from
    sequences.py   reading sample CSVs, validity, identity, k-mer divergence, the summary table
    controls.py    the real and shuffled control sets
    fold.py        ESMFold (needs a GPU and the eval group)
    structures.py  secondary structure, compactness, TM-score
eval/              the entry points, runnable anywhere: eval.py, make_controls.py,
                   compare_structures.py, plot_structure.py. What the numbers mean is in
                   eval/README.md
hpc/               how to run them on the cluster: the #BSUB job scripts, the setup script and the
                   shared settings. logs/ is where a job's .out/.err land
notebooks/         introduction.ipynb - the dataset class in a few cells
config/            empty: your Hydra config, if you use one
results/
  sequences/       sample CSVs (`sequence` column), tracked in git so that they travel to the
                   cluster with the repo. mock_data.csv ships with it
  eval/            gitignored: the metrics, the PDB files from --fold and the figures
```
