# 🚪 Backdoor Toolbox

[![License](https://img.shields.io/github/license/mr-pylin/backdoor-toolbox?color=blue)](https://github.com/mr-pylin/backdoor-toolbox/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12.8-yellow?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3128/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Last Commit](https://img.shields.io/github/last-commit/mr-pylin/backdoor-toolbox)](https://github.com/mr-pylin/backdoor-toolbox/commits/main)
[![Code Style](https://img.shields.io/badge/code%20style-black-black.svg)](https://github.com/psf/black)
![Repo Size](https://img.shields.io/github/repo-size/mr-pylin/backdoor-toolbox?color=lightblue)

**A research-oriented framework for investigating backdoor attacks and defenses in deep neural networks (DNNs).**

This repository accompanies the published research paper:

> **Backdoor Defense via Aggregation of Outsourced Models using Multi-Stage Knowledge Distillation**  
> Amirhossein Heydari, Azadeh Mansouri, and Ahmad Mahmoudi-Aznaveh.  
> *ISeCure, Volume 18, Issue 3, 2026, pp. 255-266.*  
> [Read the Paper](https://www.isecure-journal.com/article_240527.html) · [DOI: 10.22042/isecure.2026.240527](https://doi.org/10.22042/isecure.2026.240527)

Companion manuscript, thesis, and presentation artifacts:  
<https://github.com/mr-pylin/backdoor-defense-research>

## Overview

Backdoor attacks are a significant security threat to deep neural networks. By introducing malicious patterns into training data, an adversary can manipulate a model's predictions whenever a specific trigger is present, while maintaining apparently normal performance on clean inputs.

This threat becomes particularly relevant in outsourced machine learning scenarios, where users obtain pretrained models from potentially untrusted service providers and have limited control over their training processes.

**Backdoor Toolbox** provides a modular PyTorch-based environment for investigating this problem through backdoor attack implementations, defense strategies, model training, and experimental evaluation.

Its primary research contribution is a defense framework based on **model aggregation and multi-stage knowledge distillation**, designed to mitigate backdoor behavior without requiring prior knowledge of the trigger pattern or the original training process.

## Companion Artifacts Repository

The LaTeX source of the paper, the Persian M.Sc. thesis, the defense presentation, and publication/thesis figures are maintained separately in:

<https://github.com/mr-pylin/backdoor-defense-research>

Use this repository for runnable code, experiments, and checkpoints; use the artifacts repository for manuscript and thesis sources.

## Research Paper

### Backdoor Defense via Aggregation of Outsourced Models using Multi-Stage Knowledge Distillation

<details>
<summary><strong>Abstract and research motivation</strong></summary>

Backdoor attacks pose a significant threat to deep learning systems by embedding hidden malicious behavior into neural networks while preserving their accuracy on clean data. Such attacks are particularly concerning when users rely on pretrained models or outsource model training to potentially untrusted parties. This research introduces a practical defense strategy that operates without prior knowledge of the backdoor trigger or the training process, relying instead on a small trusted clean dataset. The proposed approach employs a two-stage knowledge-distillation pipeline to aggregate knowledge from multiple potentially compromised models into a new model and subsequently transfer that knowledge to a lightweight student model. Experimental evaluations on MNIST and CIFAR-10 demonstrate substantial reductions in attack success rates while preserving clean-data performance.

</details>

### Proposed Defense: Multi-Stage Knowledge Distillation

The proposed approach consists of two sequential stages.

**Stage 1 - Teacher Aggregation**

Multiple potentially compromised outsourced models act as teacher models. Their collective predictions provide the knowledge used to train an intermediate Teacher-Aggregation (TA) model using a small trusted clean dataset.

**Stage 2 - Student Distillation**

The knowledge acquired by the TA model is transferred to a lightweight student model. This produces a compact model intended to retain useful classification performance while alleviating the backdoor behavior inherited from the outsourced models.

#### Methodology

```mermaid
flowchart TD
    A["Outsourced Model 1"]
    B["Outsourced Model 2"]
    C["Outsourced Model N"]
    D["Trusted Clean Dataset"]
    E["Teacher Aggregation (TA)"]
    F["Multi-Stage Knowledge Distillation"]
    G["Lightweight Student Model"]
    H["Clean and Backdoor Evaluation"]

    A --> E
    B --> E
    C --> E
    D --> E
    E --> F
    D --> F
    F --> G
    G --> H
```

The approach aims to provide a practical defense under limited trust assumptions, without requiring access to the original training data, training procedure, or trigger specifications.

### Research Objectives

- Mitigating backdoor behavior in outsourced deep learning models.
- Aggregating knowledge from multiple potentially compromised models.
- Reducing dependence on assumptions about trigger patterns and original training procedures.
- Preserving clean-data classification performance.
- Producing a lightweight student model suitable for resource-constrained deployment.

## Repository Capabilities

Beyond the proposed research method, the repository provides a modular environment for experimenting with backdoor attacks and defense mechanisms.

### 1. Backdoor Attacks

The attack pipeline supports configurable experiments involving multiple attack configurations and trigger transformations.

Features include:

- Multiple attack configurations within a unified routine.
- Configurable trigger patterns and transformations.
- Poisoning parameters and target-label transformations.
- Dataset-specific preprocessing.
- Training and evaluation of attacked models.

### 2. Backdoor Defenses

The defense pipeline includes:

- **Ensemble Learning:** Training and evaluating an ensemble-based defense.
- **Knowledge Distillation:** Aggregating multiple teacher models into a Teacher-Aggregation model, with optional subsequent student distillation.

### 3. Experimental Evaluation

The framework provides functionality for analyzing model behavior throughout the experimental pipeline, including:

- Attack Success Rate (ASR).
- Clean Data Accuracy (CDA).
- Training and validation metrics.
- Confusion matrices.
- Feature-map visualization.
- Grad-CAM analysis.
- Model checkpoints and experiment configurations.

The modular structure allows research components to be modified and extended without redesigning the entire experimental pipeline.

## Repository Structure

```text
.
├── assets/
│   └── blend_trigger/    # Trigger background assets
│
├── src/
│   └── backdoor_toolbox/
│       ├── datasets/    # Dataset implementations
│       ├── models/      # Neural network architectures
│       ├── routines/
│       │   ├── attacks/
│       │   │   └── multi_attack/    # Multi-attack training pipeline
│       │   ├── defenses/
│       │   │   ├── ensemble_learning/
│       │   │   └── knowledge_distillation/
│       │   ├── neutral/    # Clean-model training
│       │   └── base.py     # Base experimental routine
│       │
│       ├── triggers/    # Trigger patterns and transformations
│       ├── utils/       # Metrics, logging, losses, and utilities
│       ├── config.py    # Global routine configuration
│       └── main.py      # Experiment entry point
│
├── pyproject.toml    # Project and dependency configuration
├── poetry.lock       # Locked dependencies
├── LICENSE
├── NOTICE
└── README.md
```

## Installation

### Requirements

The project was developed and configured with the following environment:

| Component | Version |
| :--- | :--- |
| Python | 3.12.8 |
| Poetry | 1.8.5 |
| PyTorch | 2.5.1+cu124 |
| TorchAudio | 2.5.1+cu124 |
| TorchVision | 0.20.1+cu124 |
| NumPy | 2.2.1 |
| Matplotlib | 3.10.0 |
| Scikit-learn | 1.6.0 |
| TorchMetrics | 1.6.1 |
| TorchInfo | 1.8.0 |

The PyTorch configuration uses CUDA 12.4 wheels. GPU execution requires a compatible NVIDIA driver.

### 1. Clone the Repository

```bash
git clone https://github.com/mr-pylin/backdoor-toolbox.git
cd backdoor-toolbox
```

### 2. Install Poetry 1.8.5

If Poetry is not already installed, follow its official installation instructions:

<https://python-poetry.org/docs/1.8/#installation>

### 3. Install Dependencies

Install the project and its dependencies:

```bash
poetry install
```

Poetry uses the project's dependency configuration and lockfile to establish the environment.

## Running Experiments

The framework uses a global configuration file to select the experimental routine and a routine-specific configuration file to define its parameters.

### 1. Select an Experimental Routine

Open:

```text
src/backdoor_toolbox/config.py
```

Uncomment the desired routine configuration.

For the proposed knowledge-distillation defense, use:

```python
routine = {
    "root": "backdoor_toolbox.routines.defenses.knowledge_distillation",
    "file": "knowledge_distillation",
    "class": "KnowledgeDistillationRoutine",
    "verbose": True,
}
```

Other available routines include:

| Category | Routine |
| :--- | :--- |
| Attack | `MultiAttackRoutine` |
| Defense | `EnsembleLearningRoutine` |
| Defense | `KnowledgeDistillationRoutine` |
| Baseline | `NeutralRoutine` |

### 2. Configure the Experiment

Each routine contains its own `config.py`.

For knowledge distillation, configure:

```text
src/backdoor_toolbox/routines/defenses/knowledge_distillation/config.py
```

Important configuration parameters include:

- Dataset and preprocessing settings.
- Teacher model architectures and checkpoints.
- Number of outsourced teacher models.
- Teacher-Aggregation model architecture.
- Student model architecture.
- Knowledge-distillation temperature and loss weighting.
- Training epochs, batch sizes, and optimizer parameters.
- Trusted clean dataset and fine-tuning subset.
- Trigger configurations and evaluation settings.
- Logging, checkpoint, and visualization directories.

**Important:** The default knowledge-distillation configuration contains example MNIST settings and a local checkpoint path. Before running the routine, configure the dataset, teacher checkpoints, and all relevant paths for your experiment.

**Dataset-Specific Notes:**

The default trigger blending strength (`alpha`) is configured for MNIST and may be too weak for CIFAR-10.

When using CIFAR-10, manually modify `alpha` in:

`src/backdoor_toolbox/triggers/transform/transform.py`

Change:

```python
alpha = random.uniform(0.05, 0.1)  # MNIST
```

to:

```python
alpha = random.uniform(0.15, 0.2)  # CIFAR-10
```

This adjustment provides stronger trigger visibility for natural image datasets such as CIFAR-10.

### 3. Execute the Pipeline

Run the selected routine using:

```bash
poetry run python src/backdoor_toolbox/main.py
```

Experimental outputs, including configurations, model weights, metrics, and visualizations, are stored in the configured logging directories.

## Reproducibility

Reproducibility is an important consideration in backdoor research.

When conducting experiments with this repository, consider the following:

- Use the same dataset splits and preprocessing configurations as the reference experiment.
- Set and preserve random seeds.
- Record teacher and student model architectures.
- Preserve model checkpoints and experimental configurations.
- Document trigger types and poisoning parameters.
- Report both ASR and clean-data accuracy.
- Keep the software environment consistent with the specified dependencies.

The configuration-driven design and experiment logging utilities help maintain a record of experimental settings and results.

For exact reproduction of the published paper, use the methodology and experimental specifications provided in the original publication rather than assuming that the repository's default configuration represents every reported experiment. Manuscript, thesis, and presentation sources are available at <https://github.com/mr-pylin/backdoor-defense-research>.

## Citation

If you use this repository or build upon the proposed defense method in academic research, please cite the following publication:

**Heydari, A., Mansouri, A., & Mahmoudi-Aznaveh, A. (2026).** Backdoor Defense via Aggregation of Outsourced Models using Multi-Stage Knowledge Distillation. *ISeCure, 18*(3), 255-266.

- **Paper:** <https://www.isecure-journal.com/article_240527.html>
- **DOI:** <https://doi.org/10.22042/isecure.2026.240527>
- **Code Repository:** <https://github.com/mr-pylin/backdoor-toolbox>
- **Artifacts Repository (paper, thesis, slides):** <https://github.com/mr-pylin/backdoor-defense-research>

### BibTeX

```bibtex
@article{heydari2026backdoor,
  title   = {Backdoor Defense via Aggregation of Outsourced Models using Multi-Stage Knowledge Distillation},
  author  = {Heydari, Amirhossein and
             Mansouri, Azadeh and
             Mahmoudi-Aznaveh, Ahmad},
  journal = {ISeCure},
  volume  = {18},
  number  = {3},
  pages   = {255--266},
  year    = {2026},
  doi     = {10.22042/isecure.2026.240527}
}
```

## Contributing

Contributions, suggestions, and discussions related to backdoor attacks, defense mechanisms, and experimental reproducibility are welcome.

If you identify an issue or would like to contribute an improvement, feel free to open a GitHub issue or submit a pull request.

- [Open an Issue](https://github.com/mr-pylin/backdoor-toolbox/issues)
- [Submit a Pull Request](https://github.com/mr-pylin/backdoor-toolbox/pulls)

## Contact

**Amirhossein Heydari**

- GitHub: <https://github.com/mr-pylin>
- Email: <amirhosseinheydari78@gmail.com>
<!-- - Website: <https://mr-pylin.github.io> -->

## License

This project's source code is distributed under the [Apache License 2.0](LICENSE).

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the applicable licensing and attribution terms.
