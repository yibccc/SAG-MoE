# Contributing to SAG-MoE

Thank you for your interest in contributing to SAG-MoE! This document provides guidelines for contributing to the project.

## Ways to Contribute

### 1. Report Bugs

If you find a bug, please open an issue with:
- **Clear title** describing the problem
- **Steps to reproduce** the bug
- **Expected behavior** vs. actual behavior
- **Environment details** (Python version, PyTorch version, GPU)
- **Error messages** or logs

### 2. Suggest Enhancements

We welcome suggestions for:
- New features
- Performance improvements
- Documentation improvements
- Code quality improvements

Please open an issue to discuss before implementing large changes.

### 3. Submit Pull Requests

#### Before You Start

1. Fork the repository
2. Create a new branch for your feature
3. Discuss major changes in an issue first

#### Development Setup

```bash
# Clone your fork
git clone https://github.com/<your-username>/SAG-MoE.git
cd SAG-MoE

# Create development branch
git checkout -b feature/your-feature-name

# Install development dependencies
pip install -r requirements.txt
```

#### Code Style

Please follow these guidelines:
- Use **4 spaces** for indentation (no tabs)
- Follow **PEP 8** style guide
- Use **meaningful variable names**
- Add **docstrings** to all functions and classes
- Add **type hints** where appropriate

Example:

```python
def compute_statistics(x: torch.Tensor, window_size: int = 96) -> torch.Tensor:
    """
    Compute statistical features from input time series.
    
    Args:
        x: Input tensor of shape [B, L, N]
        window_size: Window size for statistics computation
        
    Returns:
        Statistical features tensor of shape [B, num_features]
    """
    # Implementation here
    pass
```

#### Testing

Before submitting:
1. Test your changes on at least one dataset
2. Ensure all existing tests pass
3. Add new tests for new features

```bash
# Run a quick test
python run.py --is_training 1 --data ETTh1 --pred_len 96 --train_epochs 1
```

#### Documentation

Update documentation for:
- New features
- Changed APIs
- New parameters
- Usage examples

#### Commit Messages

Use clear, descriptive commit messages:

```
Good:
- "Add support for custom loss functions"
- "Fix memory leak in data loader"
- "Improve documentation for SAG module"

Bad:
- "fix bug"
- "update"
- "changes"
```

#### Pull Request Process

1. Update the README.md if needed
2. Update CHANGELOG.md with your changes
3. Ensure CI/CD checks pass
4. Request review from maintainers

### 4. Improve Documentation

Documentation improvements are always welcome:
- Fix typos
- Clarify confusing sections
- Add examples
- Translate documentation

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Welcome newcomers
- Accept constructive criticism
- Focus on what is best for the community

### Unacceptable Behavior

- Harassment or discrimination
- Trolling or insulting comments
- Publishing others' private information
- Other unprofessional conduct

## Questions?

If you have questions about contributing:
- Open an issue with the "question" label
- Email the maintainers: wangmin80616@163.com

## Recognition

Contributors will be recognized in:
- CONTRIBUTORS.md file
- Release notes
- Paper acknowledgments (for significant contributions)

Thank you for making SAG-MoE better!

