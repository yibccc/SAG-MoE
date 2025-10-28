# Changelog

All notable changes to SAG-MoE will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-01-28

### Added
- Initial release of SAG-MoE
- Implementation of Statistics-Aware Gating (SAG) module
- Implementation of Temporal Gating Unit (TGU) expert
- Implementation of Cross-Variable Feature Aggregation Attention (CFAA) expert
- Support for 8 benchmark datasets (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Solar, Electricity, Traffic)
- Ablation study variants (w/o CFAA, w/o TGU, w/o SAG)
- Comprehensive documentation (README, Getting Started, Examples, Architecture)
- Training and evaluation scripts for all datasets
- Batch processing scripts
- Example notebooks (coming soon)

### Features
- Linear complexity O(NL + NP) scaling with variables and sequence length
- Interpretable expert routing through statistical signals
- Efficient training on high-dimensional datasets (up to 862 variables)
- Mixed precision training support
- Multi-GPU training support
- Automatic checkpointing and early stopping
- Comprehensive logging and metrics tracking

### Documentation
- README.md with installation and usage instructions
- docs/GETTING_STARTED.md for beginners
- docs/EXAMPLES.md with practical examples
- docs/ARCHITECTURE.md with technical details
- CONTRIBUTING.md for contributors
- LICENSE (MIT)

### Scripts
- scripts/run_*.sh for each dataset
- scripts/run_ablation.sh for ablation studies
- scripts/run_all_experiments.sh for full experiment suite

### Baselines
- iTransformer implementation for comparison
- Support for running baseline models

## [Unreleased]

### Planned
- Jupyter notebook tutorials
- Pre-trained model checkpoints
- Visualization tools for gating weights
- Support for additional datasets
- Docker container for easy deployment
- Automated hyperparameter tuning
- Integration with MLflow for experiment tracking

---

## How to Update This Changelog

When contributing, add your changes under the `[Unreleased]` section using these categories:

- **Added** for new features
- **Changed** for changes in existing functionality
- **Deprecated** for soon-to-be removed features
- **Removed** for now removed features
- **Fixed** for any bug fixes
- **Security** for vulnerability fixes

