# Aspect-Based Sentiment Analysis Project

Three different approaches to Aspect-Based Sentiment Analysis: Lexicon-based, Transformer-based, and LLM-based methods.

**Example:**
- Input: "The pizza was delicious but the service was terrible."
- Output:
  - Aspect: "pizza" → Sentiment: POSITIVE (confidence: 0.95)
  - Aspect: "service" → Sentiment: NEGATIVE (confidence: 0.90)

## Three Implementations

1. **Lexicon-based**: VADER + spaCy (Fast, offline, lightweight)
2. **Transformer-based**: DeBERTa v3 (Balanced accuracy and speed)
3. **LLM-based**: Ollama Llama3 (Highest quality, slower)

## Quick Start

### 1. Installation

```bash
# Clone and navigate
git clone <repository-url>
cd sentiment_project

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. (Optional) Setup LLM Method

For LLM-based analysis:
- Download Ollama from https://ollama.ai
- Install Llama3 model:
```bash
ollama pull llama3
ollama serve
```

## How to Run

### Run Tests

```bash
# Run all tests
python run_tests.py

# Or using pytest
python -m pytest tests/test_absa.py -v
```

### Run Notebooks

```bash
# Start Jupyter
jupyter notebook

# Then open:
# - notebooks/exploration.ipynb    → Data exploration and basic examples
# - notebooks/comparison.ipynb     → Compare all 3 models with visualizations
```

**exploration.ipynb**: Test data exploration, basic functionality testing
**comparison.ipynb**: Performance comparison on 15 Amazon reviews with charts and statistics

## Basic Usage

All three methods use the same API:

```python
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import PipelineConcept_ABSA
from src.llm_absa import LLMABSAAnalyzer

# Choose one
analyzer = LexiconABSA()                    # Fast
# analyzer = PipelineConcept_ABSA()         # Balanced
# analyzer = LLMABSAAnalyzer()              # High quality

# Analyze
text = "The pizza was delicious but the service was terrible."
results = analyzer.analyze(text)

# Print results
for r in results:
    print(f"{r.aspect}: {r.sentiment} ({r.confidence:.2f})")
```

## Project Structure

```
sentiment_project/
├── src/
│   ├── lexicon_absa.py      # Method 1: VADER + spaCy
│   ├── transformer_absa.py  # Method 2: DeBERTa v3
│   └── llm_absa.py          # Method 3: Ollama Llama3
├── notebooks/
│   ├── exploration.ipynb    # Data exploration
│   └── comparison.ipynb     # Model comparison with charts
├── data/
│   └── amazon_test_samples.json    # 15 real Amazon reviews
├── results/                 # Generated charts
└── tests/
    └── test_absa.py        # Unit tests
```

## Notebooks Overview

### exploration.ipynb
- Load and explore test data
- Test basic functionality of each method
- See example outputs
- Quick start for understanding the API

### comparison.ipynb
- Compare all 3 methods on 15 Amazon reviews
- Performance metrics and statistics
- Sentiment distribution charts
- Aspect extraction comparison
- Execution time analysis
- Model strengths/weaknesses

Results are saved in `results/` folder as PNG charts.

## Troubleshooting

**spaCy model not found:**
```bash
python -m spacy download en_core_web_sm
```

**Ollama connection error:**
```bash
ollama serve
```

**Transformer model download:**
First run will auto-download ~400MB model from HuggingFace.
