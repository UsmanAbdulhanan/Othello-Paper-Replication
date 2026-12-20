[README.md](https://github.com/user-attachments/files/36622992/README.md)
# Othello-GPT: Emergent World Representations

An independent PyTorch and TransformerLens replication of:

- [Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](https://arxiv.org/abs/2210.13382) — Li et al., ICLR 2023
- [Actually, Othello-GPT Has a Linear Emergent World Representation](https://www.neelnanda.io/mechanistic-interpretability/othello) — Neel Nanda

The aim of this project is to investigate whether a transformer trained only on sequences of Othello moves learns an internal model of the board, and whether that representation is causally relevant to its predictions.

## Experiments and Results

### 1. Board State Probing

Linear and nonlinear probes are trained on the residual stream at each transformer layer to reconstruct the board state. Absolute-color (black/white/empty) and player-relative (mine/opponent/empty) representations are compared.

**Best held-out reconstruction accuracy (synthetic model):**

| Representation | Probe | Square accuracy | Exact board accuracy |
| --- | --- | ---: | ---: |
| Absolute color | Linear | 74.97% | 4.73% |
| Absolute color | Nonlinear | 98.83% | 64.08% |
| Relative color | Linear | 98.38% | 78.85% |
| Relative color | Nonlinear | 98.65% | 77.10% |

Square accuracy measures individual disc-state predictions; exact board accuracy requires all 64 squares to be correct. Each metric reports its best value across layers.

The results reproduce the main finding that relative-color board representations are largely linearly decodable.

### 2. Causal Interventions

The residual stream is modified through gradient descent on a frozen probe, while the model and probe weights remain unchanged. Interventions are applied sequentially across transformer layers and evaluated against the legal moves of the counterfactual board.

A successful example reduced the legal-move-set error from **4 to 0**.

### 3. Latent Saliency Maps

Individual disc representations are modified to measure their effect on a selected move's probability. Saliency analysis is performed using both synthetic and championship-trained Othello-GPT models.

<p align="center">
 <img width="783" height="783" alt="Screenshot From 2026-12-21 01-22-46" src="https://github.com/user-attachments/assets/3f76a9e2-98da-4127-ad54-99b3e0f20b05" />
</p>





The maps reveal sensitivity to capture-related squares and more distant board relationships. The championship model was also evaluated on 100 held-out midgame positions from 2025 tournament games, achieving **87% top-1 move legality**.

## Implementation

- Transformer training from scratch on synthetic Othello games.
- Pretrained checkpoints: [Othello-GPT on Hugging Face](https://huggingface.co/NeelNanda/Othello-GPT-Transformer-Lens).
- Championship evaluation data: [WTHOR](https://www.ffothello.org/informatique/la-base-wthor/).
- Libraries: PyTorch, TransformerLens, NumPy, Matplotlib and Seaborn.

## Replication Scope

This project reproduces the core probing, intervention and attribution methods, with partial quantitative validation. The original 2,000-case intervention benchmark was not reproduced in full. Saliency maps alone do not establish a specific strategic reasoning mechanism.

## Acknowledgements

Thanks to the authors of the [original Othello-GPT repository](https://github.com/likenneth/othello_world) and the [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) project.
