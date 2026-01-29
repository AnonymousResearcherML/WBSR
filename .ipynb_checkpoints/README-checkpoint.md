# Welcome

Thank you for visiting this repository. Here, we present a collection of experiments exploring the expressive capacity, robustness, and structural interpretability of Weighted Backward Shift Neural Networks (WBSNNs). This repository supports our ICLR 2026 submission and aims to offer an intuitive yet rigorous entry point into our framework, which leverages linear dynamics and orbit-based learning.

WBSNN is a novel orbit-based learning framework inspired by operator theory and functional analysis. This architecture offers a compelling alternative to standard neural models by capturing data geometry through orbits of backward shift dynamics, enabling **interpretable**, **data-efficient**, and **topologically robust** learning.

WBSNNs are constructed using the action of weighted backward shift operators to build representations across three learning phases: subset construction, interpolation via orbit dynamics, and generalization through learned orbit combinations. The model departs from standard architectures by explicitly incorporating linear structure and offering a strong mathematical backbone rooted in operator theory.


This repository is structured around a collection of **independent, self-contained experiments**, each corresponding to a different dataset. The aim is not just to benchmark WBSNN's performance, but to highlight its **versatility across tasks**, its **resilience to noise**, and its **ability to generalize from minimal data** using principled interpolation mechanisms.

The current experiments span a diverse collection of datasets—including sensor drift, spoken letter recognition, order book time series, air pollution prediction, sentiment classification, and image recognition—chosen to reflect the range of challenges WBSNNs can handle. Each dataset brings a unique structure: some are noisy and high-dimensional (ISOLET, Gas Sensor), others are time-indexed and volatile (FI-2010, Beijing Multi-Site PRSA2017), and a few provide geometric or textual complexity (Swiss Roll, IMDb). This diversity validates the versatility of WBSNNs in adapting to heterogeneous data domains with a consistent architecture and learning strategy.

We emphasize that the codebase is evolving. The implementations here are intentionally kept simple-all experiments were conducted using only CPU on a local Jupyter environment and may be far from optimal in terms of speed and engineering polish—demonstrating that WBSNN can deliver strong results even under modest computational constraints. We are actively working to improve scalability, efficiency, and usability in future iterations. Nonetheless, every experiment included has been designed to illustrate specific theoretical properties of WBSNNs and their performance under realistic constraints.

Each run follows the same pipeline: preprocessing, Phase 1 orbit construction, Phase 2 interpolation (exact or relaxed), and Phase 3 generalization via MLP-learned coefficients. We encourage you to explore the individual notebooks to appreciate how orbit-driven inductive bias adapts to different data geometries and learning challenges.

We hope this repository serves not only as an empirical validation of our theory but also as a springboard for further applications of structured linear dynamics in deep learning.


New to WBSNN? Start with **Swiss Roll — Experiment 1: Visualizing Interpretability**: a noisy 3D roll (120 training points; binary label by $t$ above/below its median) where \~5 anchors (\~6% of train) form two tiny orbit sets $D_k$; Phase-2 exactly interpolates those anchors (alignment residuals $\lesssim 10^{-6}$), and Phase-3’s $\alpha_{k,m}$ head turns each prediction into a short, human-parsable recipe over that geometric scaffold, making the geometry and budget choices tangible.


We evaluate WBSNN across compressed-feature, drifted, and time-series regimes with strict discovery-budget caps (1–15%) and low-rank bottlenecks (PCA d=5–50), comparing α\_k and α\_{k,m} heads against strong linear, kernel, tree and operator-theoretic baselines.


You will find experiments covering:

* **Synthetic manifolds (Swiss Roll)** —We run four Swiss-roll tracks: (1) interpretability on raw 3D, (2) RFF→PCA variants (noisy 5-class, label-noise, multi-roll (4 spirals), regression), (3) polynomial embedding with explicit quadratics + spurious features under rising noise, and (4) raw 3D stress tests. Protocol: fixed 80/20 pools, train-only standardization, tight PCA bottlenecks (d=5–15), and tiny discovery budgets (4–20%) with Phase-2 norms concentrating near zero.
* **CIFAR-100 (compressed, capped classes)** — We do not train on the full benchmark. Instead we build a small-but-stubborn variant: 30 classes, ≤500 images/class (≤15k balanced candidates), and a matching filtered test split. 
* **MNIST (compressed, low-rank)** — PCA (d=5/15/30) to test bottlenecked recognition vs head capacity.
* **Air pollution regression (PRSA2017)** — multi-site time series with seasonality + missingness; chronological train/test.
* **High-frequency order book (FI-2010)** — volatile time-series classification with strict chronological split.
* **Gas Sensor Drift** — long-horizon drift, 10 batches over 36 months; chronological split; robustness to distribution shift.
* **IMDb sentiment (text)** — mean-pooled GloVe → PCA (d=10/20/50); sparse lexical signal without word order.
* **ISOLET speech (multiclass)** — high-dimensional, highly correlated acoustics; tests stability in correlated feature spaces.
* **Noisy linear classification (Bayes-known)** — A 15k-sample, 50-D construction with exactly five informative coordinates and a linear Bayes boundary (margin weights scaled to 0.4). We add heavy-tailed Student-t noise (df=2.5) that is heteroskedastic—largest near the decision boundary—and inject label flips (\~8% overall, peaking \~20% at the boundary). One spurious feature agrees with the label 60% of the time; the remaining 44 features are nuisance mixes of the informative coords plus Gaussian noise. Train/test are IID (same mixer; no covariate shift). We study calibrated learning near the Bayes frontier while WBSNN ignores the spurious cue, stays stable under heavy tails, and scales with information over capacity.



 Each experiment ships with a self-contained markdown that first lays out the dataset and its geometry—what the inputs look like, how labels are constructed, the noise model, sample sizes, PCA compression choices (e.g., $d=5\ldots50$), and the train/test protocol (IID vs. strict chronological for PRSA2017, FI-2010, and Gas Sensor Drift). It then details the WBSNN pipeline end-to-end: Phase-1/2 “discovery” budgets (typically 1–10%), the PCA bottleneck that defines the working latent space, Phase-2 alignment checks (including when interpolation residuals collapse to \~0), and the Phase-3 heads we study—$\alpha_k$ and the richer $\alpha_{k,m}$. All head variants share the same Phase-1/2 orbit dictionary; only the Phase-3 MLP trunk differs. In the main protocol, α\_{k,m} and α\_k use a shared trunk; we also report an ablation where α\_k has its own trunk, evaluated on Gas Sensor Drift, ISOLET, and Beijing PRSA2017. We adopt α\_k (shared) rather than α\_k (separate) in the main protocol because the shared trunk amortizes features across classes, gives higher effective expressivity at the same discovery budget, and empirically overfits less in low-data and noisy regimes.
 
 Note: Unless otherwise specified, α\_k denotes the shared-trunk variant in all tables and plots; runs with the separate-trunk ablation are explicitly labeled α\_k (separate).

For context, each markdown compares WBSNN to strong baselines organized by family and matched to the domain: linear heads (logistic/linear regression, LinearSVC) across all tabular and compressed-feature settings; kernel methods (RBF-SVM, Kernel Ridge, Nyström, Random Fourier Features) on IMDb, synthetic manifolds, Isolet, and FI-2010; tree ensembles (Random Forest, Gradient Boosted Trees (XGBoost), ExtraTrees) on synthetic, CIFAR-100, MNIST, and drifted sensors; neural baselines tailored to modality (MLPs everywhere; CNN/LeNet/ResNet-18 for images; Linformer and NAIS-Net as operator-theoretic-inspired sequence/dynamical models) and operator-learning models where they’re most relevant (DeepONet, Fourier Neural Operator). We also include Diffusion Maps+LogReg and Laplacian-regularized Logistic on Swiss-Roll and noisy-linear, Scattering2D and Hankel-SVD+LDA on images and sensors, CORAL and time-delay ridge on drift. On PRSA2017 specifically, we include sequence/dynamics baselines: LSTM (lag=24) as a neural sequence model and EDMD (polynomial lift, lag=24, degree=2) as an operator-theoretic/Koopman baseline. We also include nonparametric and graph-based baselines—k-NN (k=15, Euclidean) and Label Propagation (RBF affinity)—reported on ISOLET and all Swiss-Roll tracks (RFF, polynomial, raw 3D), and, where applicable, on other compressed-feature classification tasks; for regression we also report k-NN regression on Swiss-Roll. Finally, each file closes with focused analysis rather than a data dump: what interpolation regime we’re in and why, how topology (e.g., multi-roll spirals) or compression tightens margins, when a smaller $d$ acts as a built-in denoiser under additive noise, how chronological splits expose real drift, which baselines win in near-linear regimes versus when $\alpha_{k,m}$ pulls ahead under nonlinearity or severe compression, and where budget-scaling curves and error bars confirm that gains are stable and reproducible.


## Start Here

To get a rapid sense of WBSNN's theoretical strength in practice, we recommend beginning with these standout experiments:

- **Swiss Roll**: A nontrivial synthetic manifold showing WBSNN’s capacity to disentangle nonlinear geometry and achieve high test accuracy without convolutions or attention mechanisms.

- **ISOLET**: Highlights WBSNN’s strength in multiclass acoustic classification tasks with structured orbit combinations and interpretable feature compression.
 
- **Gas Sensor Drift**: Reveals WBSNN's robustness under severe distribution shift and high noise, with consistent results across multiple training sizes and input dimensions.

- **FI-2010 Order Book**: Validates temporal stability and efficient interpolation over financial microstructure data with discontinuities, using low-dimensional PCA projections.

- **IMDb Sentiment**: Demonstrates strong generalization in sparse, noisy, and high-dimensional text embeddings using simple orbit structures and class-agnostic interpolation.


These cases reflect how orbit-based learning adapts to radically different topologies, modalities, and learning goals, from binary sentiment over words to multi-class speech and sensor-based drift. They offer immediate insight into WBSNN's capacity to interpolate structure and generalize across a wide spectrum of domains.

We invite you to explore, critique, and build upon this work: WBSNN is just the beginning.

