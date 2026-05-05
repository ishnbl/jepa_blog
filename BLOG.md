# From Pixels to Understanding: Self-Supervised Learning, JEPAs, and LeJEPA

*by Ishaan Bansal*

---

## The Problem with Supervised Learning

Modern deep learning has achieved remarkable feats, but most of it rests on a fragile foundation: human-annotated labels. Labels are expensive, slow to produce, and encode human biases — they teach models to mimic our categorizations rather than to genuinely understand the world.

**Self-Supervised Learning (SSL)** is the alternative. Instead of labels, SSL trains models to find patterns in raw data by exploiting structure inherent to the data itself — hide a piece, predict it; compare two views, align them. The payoff is access to the internet's worth of unlabeled data, essentially infinite.

---

## Latent Spaces: Where the Real Learning Happens

Raw pixels are a terrible representation. A $224 \times 224$ image has $150{,}528$ dimensions, most of which encode irrelevant noise — lighting variation, background clutter, slight positional shifts. A well-trained encoder compresses this into a **latent space**: a lower-dimensional, abstract manifold where semantic meaning is geometrically encoded.

The ideal latent space satisfies one key property:

> A photo of a dog in snow and a photo of the same dog in grass should map to the *same point*, because the underlying concept is identical.

---

## A Taxonomy of SSL Methods

Before JEPAs, SSL fell into two broad families:

**Contrastive Learning (e.g., SimCLR)**
Take an image, generate two augmented views (crop, color-jitter, flip), and train the encoder to pull their latent representations together. To prevent collapse, you also need *negative examples* — representations from *different* images that get pushed apart.

**Non-Contrastive Learning (e.g., BYOL, DINO)**
Predict one view from another using architectural tricks — stop-gradients, momentum (EMA) target networks — to stabilize training without needing negatives. These "heuristics" work empirically, but their theoretical justification remains murky.

---

## Evaluating Representation Quality

Since there are no labels during training, how do we know if a learned representation is any good?

- **Linear Probing**: Freeze the encoder entirely. Attach a single linear layer on top and train it on labeled data. If a *linear* classifier gets high accuracy, it proves the SSL encoder has disentangled the data into linearly separable, semantically meaningful clusters.
- **k-Nearest Neighbors (k-NN)**: Without any training, check whether the $k$ closest vectors in the latent space (by cosine similarity) belong to the same semantic class.
- **Downstream Transfer**: Use the encoder as a backbone for object detection or segmentation. A good latent space dramatically reduces the labeled data needed to fine-tune.

---

## Enter JEPA: Joint-Embedding Predictive Architectures

JEPAs represent a conceptual shift: instead of reconstructing missing pixels, **predict missing information directly in latent space**.

The architecture has three components:

| Component | Role |
|---|---|
| Context Encoder $E_\theta$ | Maps visible context $x$ to $s_x = E_\theta(x)$ |
| Target Encoder $E_{\bar\theta}$ | Maps target $y$ to $s_y = E_{\bar\theta}(y)$, often an EMA of $\theta$ |
| Predictor $P_\phi$ | Given $s_x$ and a condition $z$ (e.g., position), predicts $\hat{s}_y = P_\phi(s_x, z)$ |

The training objective is simple:

$$\mathcal{L} = \|\hat{s}_y - s_y\|_2^2$$

Why is latent prediction better than pixel prediction? Because when you encode an entire image through the target encoder, each patch embedding carries **global context** — a patch of fur doesn't just encode texture, it encodes "fur that is part of an ear that belongs to a dog." Predicting in this abstract space forces the model to learn semantic features, not microscopic texture.

---

## I-JEPA: The Flagship Implementation

I-JEPA instantiates the JEPA framework for images with four key design choices:

1. **No data augmentations** — unlike SimCLR or BYOL, no handcrafted color-jitter or resizing.
2. **Semantic masking** — predict latent representations of masked patches from visible context patches.
3. **Multi-block targets** — a single large context block predicts multiple smaller, potentially overlapping target blocks.
4. **Asymmetric architecture** — strict asymmetry between context and target encoders prevents representation collapse.

### Step-by-Step Walkthrough

Consider a $32 \times 32$ image divided into $8 \times 8$ patches, giving a $4 \times 4$ grid of 16 patches.

**Step 1 — Patching**: The image is tokenized into $N$ non-overlapping patches.

**Step 2 — Target Encoder (full forward pass)**: The *entire unmasked image* passes through the target encoder $E_{\bar\theta}$, producing a dense embedding for every patch:
$$s_y = \{s_{y_1}, s_{y_2}, \ldots, s_{y_{16}}\}$$
Because the target encoder sees the whole image, each embedding carries full global context.

**Step 3 — Block Sampling**: $M$ target blocks are randomly sampled (e.g., $M = 4$). Each block is defined by a random scale (e.g., 15% of image area) and aspect ratio. Suppose block $B_1$ covers patches $\{6, 7, 10, 11\}$.

**Step 4 — Extracting in Representation Space**: The target for block $B_1$ is simply:
$$s_y^{(1)} = \{s_{y_6}, s_{y_7}, s_{y_{10}}, s_{y_{11}}\}$$

**Step 5 — Mask Tokens**: To tell the predictor *where* to predict, we construct mask tokens:
$$m_j = \underbrace{v_{\text{mask}}}_{\text{shared learnable vector}} + \underbrace{p_j}_{\text{positional embedding}}$$
Token $m_6$ encodes "I am a missing patch at position 6."

**Step 6 — Predictor Loop**: The predictor $P_\phi$ runs $M$ separate times. In each run, it takes the context output $s_x$ and the mask tokens for one block, uses self-attention so mask tokens gather visual clues from context, and outputs $\hat{s}_y^{(m)}$.

Running $M$ times with the *same* context but *different* target regions forces the model to build a comprehensive, holistic understanding of the entire scene.

---

## The Threat of Representation Collapse

Both contrastive and non-contrastive SSL face the same adversary: **representation collapse**.

The training signal asks the encoder to make the latent representations of two views similar. But neural networks are lazy optimizers. They discover a trivial cheat:

> Map *every* input to the same constant vector, e.g., $\mathbf{0} \in \mathbb{R}^d$.

The loss drops to zero. The model has learned nothing. This is the collapse problem, and every serious SSL method must have an answer to it.

---

## VICReg: A Principled Anti-Collapse Objective

VICReg addresses collapse directly by decomposing the loss into three explicit terms over a batch of embeddings $Z$:

**Invariance** — pull augmented views together:
$$\mathcal{L}_{\text{inv}}(Z, Z') = \frac{1}{N} \sum_{i=1}^{N} \|z_i - z'_i\|_2^2$$

**Variance** — hinge loss forcing each embedding dimension's standard deviation above a target $\gamma$, preventing point collapse:
$$\mathcal{L}_{\text{var}}(Z) = \frac{1}{d} \sum_{j=1}^{d} \max\!\left(0,\; \gamma - \sqrt{\operatorname{Var}(Z_{:,j}) + \epsilon}\right)$$

**Covariance** — penalize off-diagonal entries of the covariance matrix $C(Z)$, preventing dimensional collapse where all dimensions encode the same feature:
$$\mathcal{L}_{\text{cov}}(Z) = \frac{1}{d} \sum_{i \neq j} [C(Z)]_{i,j}^2$$

---

## LeJEPA: Collapse-Free Learning Without Heuristics

LeJEPA takes a different, arguably more elegant route. It combines two opposing forces in a single objective.

### Global vs. Local Views

LeJEPA operates by comparing crops of the same image:

- **Global views** $V_g$: Large crops capturing the "big picture" (e.g., the whole dog).
- **Local views** $V_l$: Smaller crops capturing fine details (e.g., just a paw).

The goal: force the network to recognize that local and global views describe the same underlying entity.

### The Prediction Loss $\mathcal{L}_{\text{pred}}$

A naïve approach would compute squared distances between every local-global view pair — computationally expensive. LeJEPA exploits a geometric shortcut: **pulling a point toward a set of points is equivalent to pulling it toward their centroid**.

Define $\mu_n$ as the average embedding of the global views for sample $n$. Then:

$$\mathcal{L}_{\text{pred}} = \frac{1}{V} \sum_{v'=1}^{V} \|\mu_n - z_{n,v'}\|_2^2$$

This is mathematically exact and far cheaper to compute.

### SIGReg: Sketched Isotropic Gaussian Regularization

If only $\mathcal{L}_{\text{pred}}$ is used, collapse is inevitable. SIGReg is the counter-force. It frames collapse prevention as a **formal statistical hypothesis test**: are the embeddings distributed as an isotropic Gaussian $\mathcal{N}(0, I_d)$?

Testing this directly in high dimensions is statistically brittle. SIGReg instead uses **Cramér-Wold sketching**: if a $d$-dimensional distribution is $\mathcal{N}(0, I_d)$, then *every* 1D projection onto a unit vector $\mathbf{a} \in \mathbb{R}^d$ must be $\mathcal{N}(0, 1)$.

**The Procedure:**

1. **Sample random directions**: Draw a matrix $A \in \mathbb{R}^{d \times M}$ from $\mathcal{N}(0, 1)$, normalize each column to the unit hypersphere.

2. **Project to 1D**: $Z_{\text{proj}} = Z A \in \mathbb{R}^{N \times M}$. Each of the $M$ columns is an independent 1D projection of the batch.

3. **Compute Empirical Characteristic Function (ECF)**: For a projection column and evaluation point $t$, the ECF is:
$$\hat{\varphi}(t) = \frac{1}{N} \sum_{i=1}^{N} e^{i t z_i} = \frac{1}{N} \sum_{i=1}^{N} \bigl[\cos(t z_i) + i \sin(t z_i)\bigr]$$
The Euler form keeps all values strictly bounded in $[-1, 1]$, guaranteeing no exploding gradients.

4. **Epps-Pulley test**: Compare the ECF to the theoretical CF of a standard Gaussian $\varphi^*(t) = e^{-t^2/2}$, weighted by a Gaussian window and integrated over an evaluation grid. This yields a scalar penalty per direction.

5. **Aggregate**:
$$\text{SIGReg}(Z) = \frac{1}{M} \sum_{m=1}^{M} \mathcal{T}(Z \mathbf{a}_m)$$

The **magic of SGD**: in any single step, only $M$ random angles are corrected. But on the next batch, $M$ entirely new random angles are sampled. Over thousands of steps, the encoder is bombarded from every conceivable direction in $\mathbb{R}^d$, forcing the embeddings onto a perfect uniform Gaussian hypersphere.

SIGReg scales $\mathcal{O}(N)$, has bounded gradients by construction, and requires zero hand-tuned hyperparameters beyond $M$ (the number of sketch directions).

### The Full LeJEPA Objective

$$\boxed{\mathcal{L}_{\text{LeJEPA}} = (1 - \lambda)\,\mathcal{L}_{\text{pred}} + \lambda\,\text{SIGReg}(Z)}$$

- $\mathcal{L}_{\text{pred}}$ **pulls**: local views of the same image toward their global centroid.
- $\text{SIGReg}$ **pushes**: all embeddings to spread across a Gaussian manifold.
- $\lambda \in [0, 1]$ is the **single knob** balancing these forces.

No stop-gradients. No momentum networks. No ad-hoc augmentation schedules. Just math.

---

## LeWorldModel: From Perception to Dynamics

JEPAs naturally extend to **world models** — latent-space simulators that let autonomous agents plan without ever touching the real environment.

### Architecture

- **Encoder** $\text{enc}_\theta$: Maps a raw pixel frame $o_t$ to a latent state $z_t$.
- **Predictor** $\text{pred}_\phi$: Given $z_t$ and action $a_t$, predicts the next latent state: $\hat{z}_{t+1} = \text{pred}_\phi(z_t, a_t)$.

### Planning in Latent Space

$$z_1 \xrightarrow{a_1} \hat{z}_2 \xrightarrow{a_2} \cdots \xrightarrow{a_H} \hat{z}_H \quad \xrightarrow{\text{Cost}} \quad z_g$$

The predictor autoregressively imagines a rollout of $H$ steps. A goal observation $o_g$ is encoded to $z_g$. A solver iteratively updates the action sequence $\{a_1, \ldots, a_H\}$ to minimize the distance between the imagined final state and the goal.

### The Objective

**Prediction loss** — learn the environment's causal dynamics:
$$\mathcal{L}_{\text{pred}} = \|\hat{z}_{t+1} - z_{t+1}\|_2^2$$

Without a regularizer, the encoder collapses to a constant — $z_t = \mathbf{0}$ for all $t$. The prediction loss trivially reaches zero.

**Anti-collapse** — the exact same SIGReg machinery as LeJEPA:

$$\boxed{\mathcal{L}_{\text{LeWM}} = \mathcal{L}_{\text{pred}} + \lambda\,\text{SIGReg}(Z)}$$

Just two terms. One hyperparameter.

Compare this to baselines like PLDM, which required a **7-term loss with 6 hyperparameters** just to avoid collapse. Other methods (DINO-WM) sidestepped the problem by freezing pre-trained vision encoders — cheating their way out of end-to-end training.

### What LeWM Achieves

- **15M parameters**, trains on a single GPU in a few hours.
- Plans up to **48× faster** than foundation-model-based world models.
- Competitive across diverse 2D and 3D control tasks.
- The latent space naturally encodes **physical structure**: positions, velocities, and causal dynamics can be probed directly from embeddings.
- The model's prediction error acts as a **"surprise" metric**, reliably detecting physically implausible events — proof that it learned the rules of the environment, not just its statistics.

---

## Summary

| Concept | Key Idea |
|---|---|
| SSL | Train on raw data without labels by predicting hidden structure |
| Latent Space | Compress noise away; encode semantic meaning geometrically |
| JEPA | Predict in latent space, not pixel space — use global context |
| Collapse | Lazy encoder cheat: constant output, zero loss, zero learning |
| VICReg | Variance + Covariance terms explicitly prevent collapse |
| LeJEPA | Centroid prediction loss + SIGReg; one hyperparameter, zero heuristics |
| SIGReg | Sketched Gaussian test via Cramér-Wold + Epps-Pulley; $\mathcal{O}(N)$, bounded gradients |
| LeWM | Extends LeJEPA to dynamics; 2-term loss, end-to-end, 48× faster planning |

The trajectory is clear: by grounding SSL in rigorous statistical theory rather than empirical heuristics, LeJEPA and LeWM point toward a future where both perception and action emerge from a single, mathematically principled objective.

---

*Based on the LeJEPA presentation by Ishaan Bansal, VLG @ IIT Roorkee.*
