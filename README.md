# Movie Recommendation with Graph Neural Networks

A recommender system that models user–movie ratings as a **bipartite graph**, predicts ratings with a **Graph Convolutional Network (GCN)** and produces personalised movie recommendations.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.x-3C2179)](https://pyg.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](movie-recommendation-with-gnn.ipynb)

---

## 📊 Results

Measured on MovieLens Latest Small, on a **10% test split the model never sees**. A single data split can be lucky or unlucky, so the headline result is the average over **5 seeds** (each with a different data split and initialisation):

| Model | Test RMSE ↓ (5 seeds, mean ± std) | Improvement over bias baseline |
|---|---|---|
| Global mean (~3.5 stars for everyone) | 1.0473 ± 0.0082 | — |
| User + movie bias | 0.8762 ± 0.0079 | 0 |
| GNN, leaky training (previous method) | 0.8726 ± 0.0056 | 0.0037 |
| **GNN (this project)** | **0.8637 ± 0.0053** | **0.0125** |

- RMSE is on the star scale (0.5–5): 0.86 means predictions are off by about 0.86 stars on average.
- The GNN beats the strong "user + movie bias" baseline on **5 out of 5 seeds**. The gain is ~1.4% RMSE: small but consistent.
- The step-by-step run in the notebook (seed 42) gives a test RMSE of 0.8470 (bias baseline 0.8622). That seed is a bit luckier than average; use the 5-seed average for comparisons.

<img src="docs/training_curve.png" alt="Training curve" width="640">

**Example recommendations** (user 2; among movies the user has not rated that were rated at least 20 times in the training data):

| # | Movie | Predicted rating |
|---|---|---|
| 1 | The Philadelphia Story (1940) | 4.47 |
| 2 | Dr. Strangelove (1964) | 4.45 |
| 3 | Lawrence of Arabia (1962) | 4.44 |
| 4 | The Godfather (1972) | 4.41 |
| 5 | Rear Window (1954) | 4.41 |

---

## 🧭 How it works

```mermaid
flowchart LR
    R[("ratings.csv")] --> S["80% train<br/>10% validation<br/>10% test"]
    S -->|training ratings| G["Bipartite graph<br/>user ⇄ movie<br/>weight = rating<br/>(30% hidden during training)"]
    G --> E["Encoder<br/>Embedding + 2 × GCNConv"]
    E --> D["Edge decoder<br/>MLP([u, m, u×m]) + biases"]
    D --> P["Rating prediction<br/>(0.5 – 5 stars)"]
    P --> O["Top-K recommendations<br/>(unrated movies)"]
```

1. **Split:** Ratings are randomly split into 80% train, 10% validation and 10% test. The graph is built from training ratings only; test ratings never leak into the model.
2. **Graph:** Users and movies are nodes, every rating is an undirected edge, and the rating is used as the edge weight.
3. **Encoder:** Every node has a learned embedding (`nn.Embedding`, 128 dimensions). Two `GCNConv` layers enrich it with information from neighbouring nodes; the layer outputs are averaged.
4. **Edge decoder:** For a user–movie pair, a small MLP predicts the rating from `[user, movie, user × movie]`. The global mean and learned user and movie biases are added.
5. **Training:** MSE loss, AdamW, dropout 0.5. **Leak-free training:** in every epoch a random 30% of the training ratings are removed from the message-passing graph, and the loss is computed only on those ratings. The model thus learns to predict a rating without "seeing" it as an edge weight, which matches the situation at evaluation time. Validation and test use the full training graph. Training stops when the validation RMSE has not improved for 20 epochs, and the best model is restored.
6. **Recommendation:** A rating is predicted for every movie the user has not rated. The highest-scoring movies among those rated at least `min_ratings` times are recommended.

---

## 🚀 Getting started

### Dataset

Download [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) from GroupLens and extract it into `data/`:

```bash
mkdir -p data
```

```bash
curl -L -o data/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
```

```bash
unzip data/ml-latest-small.zip -d data
```

The data is not committed: the MovieLens licence does not allow redistribution. The notebook finds the data automatically:

- On Kaggle: `/kaggle/input/movielens100k`
- Locally: `data/ml-latest-small`
- Anywhere else: set the `MOVIELENS_DIR` environment variable.

### Locally

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook movie-recommendation-with-gnn.ipynb
```

On a CPU the main training takes about 1 minute and the 5-seed robustness check (section 8) about 10 minutes; a GPU is used automatically if available. Lower `N_SEEDS` to shorten the robustness check.

### Kaggle / Colab

Upload the notebook, uncomment the `%pip install torch-geometric` line in the first cell and add the MovieLens dataset.

---

## 🛠️ Bugs in the first version and fixes

The first version reported an RMSE (0.31) that looked good, but the model could not make recommendations. Issues confirmed by re-running the original code:

| Issue | Effect | Fix |
|---|---|---|
| Predictions were taken from the **user** node only, via `out[edge_index[0]]` | The movie was never taken into account; **all movies got the same score** for a user. For example, the 29 movies rated by user 2 had a single predicted value. | Edge decoder that uses both the user and the movie |
| Edges only pointed from users to movies | Users never received information from movies | Undirected graph (`to_undirected`) |
| No train/test split (`train_test_split` was imported but never used) | The reported RMSE was a training error | 80% / 10% / 10% split; test data never leaks into the model |
| RMSE was reported on ratings normalised to 0–1 | 0.31 is **≈1.25** on the star scale, worse than predicting the global mean for everyone (≈1.04) | All metrics on the star scale, alongside baselines |
| `get_recommendations` ran the model on a new graph made only of "user → unrated movies" edges and zipped the node outputs with the movie list in order | Movies were often assigned the outputs of **user nodes**; recommendations were random | Encoding with the training graph, edge prediction for each candidate movie |
| De-normalisation was a no-op because the normalised rating variable had been overwritten | Non-star values such as "Estimated Rating: 0.48" were shown | Predictions directly on the star scale |
| Node features were an identity matrix, `torch.eye(10,334)` | ~400 MB of memory | `nn.Embedding`, which does the same job |
| Data was read with PySpark and immediately pulled to a single machine with `.collect()`; the RAPIDS settings had no effect because the plugin was not installed | Unnecessary JVM and ~300 MB install | pandas |
| During training the model saw the rating it had to predict as an edge weight in message passing (also in the first fixed version) | The gain over the bias baseline was small and seed-dependent (0.0037; the baseline won on one seed) | Leak-free training: gain 0.0125, on 5 out of 5 seeds |
| Results were reported for a single seed | Seed 42 is luckier than average; the gain looked larger than it is | Mean and standard deviation over 5 seeds |

---

## ⚠️ Limitations

- Ratings were split randomly. In a real recommender system a time-based split (train on the past, test on the future) gives a more realistic measurement.
- The model cannot predict for new users with no ratings or movies that have never been rated (the cold-start problem).
- At this data size the GNN's gain over the bias model is small (~1.4% RMSE). The contribution of graph structure usually grows on larger datasets.
- Not tried: mini-batch training, sweeping the hidden-edge ratio (30%), and ranking metrics such as Precision@K or NDCG. The model was trained for rating prediction; ranking quality was not measured separately.

## 📁 Project structure

```text
├── movie-recommendation-with-gnn.ipynb   # Data, model, training, results, recommendations and 5-seed robustness check
├── docs/training_curve.png               # README image
├── requirements.txt
└── README.md
```

## 🙏 Acknowledgements

- [MovieLens](https://grouplens.org/datasets/movielens/): F. Maxwell Harper and Joseph A. Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 5, 4 (2015).
- [PyTorch Geometric](https://pyg.org/)
