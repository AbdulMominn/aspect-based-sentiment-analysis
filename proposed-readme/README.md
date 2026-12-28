# Aspect-Based Sentiment Analysis

A Python project comparing lexicon, transformer and local language-model approaches to aspect-based sentiment analysis.

## Overview

Aspect-based sentiment analysis identifies sentiment about individual aspects of a text. This project provides three implementations with a common analysis interface.

## Approaches

- Lexicon-based analysis uses VADER and spaCy.
- Transformer-based analysis uses a DeBERTa ABSA model from Hugging Face.
- LLM-based analysis uses a local model through Ollama.

The approaches have different dependencies and execution requirements. Evaluate them on the data relevant to your use case.

## Technology stack

- Python
- spaCy and VADER
- PyTorch and Hugging Face Transformers
- Ollama
- Jupyter notebooks

## Setup

Create a virtual environment from the repository root

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install spacy vaderSentiment sympy
python -m spacy download en_core_web_sm
```

The additional packages are imported by the source. On Windows, activate the environment using `.venv\Scripts\activate`.

The transformer implementation downloads `yangheng/deberta-v3-base-absa-v1.1` when needed. For the LLM implementation, install Ollama and pull its default model

```bash
ollama pull llama3
```

## Usage

For example, the lexicon implementation can be used from Python

```python
from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()
results = analyzer.analyze("The food was good but the service was slow.")
print(results)
```

The other implementations are in `src/transformer_absa.py` and `src/llm_absa.py`.

## Testing

```bash
python run_tests.py
```

Some tests may require model downloads or a running Ollama instance. Review the tests before running them in an offline environment.

## Notebooks

The `notebooks/` directory includes exploration and comparison notebooks. Install Jupyter if needed and start it from the repository root

```bash
pip install jupyter
jupyter notebook
```

## Project structure

```text
src/         Analysis implementations and shared utilities
tests/       Automated tests
notebooks/   Exploration and comparison notebooks
data/        Project data
results/     Saved results
run_tests.py Test runner
```
