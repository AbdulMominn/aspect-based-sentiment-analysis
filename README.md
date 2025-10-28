# Aspect-Based Sentiment Analysis Project

A comprehensive implementation of Aspect-Based Sentiment Analysis using three different approaches: Lexicon-based, Transformer-based, and LLM-based methods.

## Project Overview

This project implements ABSA (Aspect-Based Sentiment Analysis) to identify specific aspects mentioned in text and determine the sentiment expressed toward each aspect. Unlike traditional sentiment analysis, ABSA provides fine-grained analysis of different features or attributes mentioned in reviews.

**Example:**
- Input: "The pizza was delicious but the service was terrible."
- Output:
  - Aspect: "pizza" → Sentiment: POSITIVE (confidence: 0.95)
  - Aspect: "service" → Sentiment: NEGATIVE (confidence: 0.90)

## Features

- **Three different ABSA implementations** with unified API:
  - Lexicon-based (VADER + spaCy)
  - Transformer-based (DeBERTa v3)
  - LLM-based (Ollama Llama3)
- Easy-to-use interface for all methods
- Comprehensive test suite with real Amazon reviews
- Interactive Jupyter notebooks for exploration and comparison
- Support for custom sentiment lexicons and pre-trained models
- Detailed performance comparison and visualizations
- Real-world test data from Amazon product reviews

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd sentiment_project
```

2. Create a virtual environment (recommended):
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

4. Download spaCy language model:
```bash
python -m spacy download en_core_web_sm
```

5. For LLM-based method, install Ollama:
   - Download from: https://ollama.ai
   - Pull the Llama3 model: `ollama pull llama3`
   - Start Ollama service: `ollama serve`

## Project Structure

```
sentiment_project/
├── README.md
├── requirements.txt
├── run_tests.py             # Test runner script
├── notebooks/
│   ├── exploration.ipynb    # Data exploration
│   └── comparison.ipynb     # Model comparison with visualizations
├── data/
│   ├── test_samples.json           # Labeled test data
│   └── amazon_test_samples.json    # Real Amazon reviews (15 samples)
├── results/
│   ├── model_aspects_comparison.png
│   ├── sentiment_distribution.png
│   └── overall_sentiment_comparison.png
├── src/
│   ├── __init__.py
│   ├── base.py              # Base classes and interfaces
│   ├── lexicon_absa.py      # Implementation 1: Lexicon-based (VADER)
│   ├── transformer_absa.py  # Implementation 2: Transformer-based (DeBERTa)
│   ├── llm_absa.py          # Implementation 3: LLM-based (Ollama Llama3)
│   └── utils.py             # Helper functions
└── tests/
    ├── test_absa.py         # Unit tests
    └── __pycache__/         # Python cache
```

## Usage

### Basic Usage

All three implementations follow the same unified API:

```python
from src.lexicon_absa import LexiconABSA
from src.transformer_absa import PipelineConcept_ABSA
from src.llm_absa import LLMABSAAnalyzer

# Choose your implementation
analyzer = LexiconABSA()
# or
analyzer = PipelineConcept_ABSA()
# or
analyzer = LLMABSAAnalyzer()

# Analyze text
text = "The pizza was delicious but the service was terrible."
results = analyzer.analyze(text)

# Print results
for r in results:
    print(f"Aspect: {r.aspect} | Sentiment: {r.sentiment} | Confidence: {r.confidence:.2f}")
```

### Method 1: Lexicon-Based ABSA

Uses spaCy for text processing and VADER for sentiment scoring:

```python
from src.lexicon_absa import LexiconABSA

analyzer = LexiconABSA()
text = "The camera quality is excellent but battery life is poor."
results = analyzer.analyze(text)
```

**How it works:**
1. Extracts noun phrases as potential aspects using spaCy
2. Creates a context window around each aspect
3. Uses VADER sentiment lexicon to score the context
4. Assigns sentiment label based on compound score

### Method 2: Transformer-Based ABSA

Uses pre-trained DeBERTa v3 model from HuggingFace with pipeline approach:

```python
from src.transformer_absa import PipelineConcept_ABSA

analyzer = PipelineConcept_ABSA()

# Analyze text (auto-extracts aspects)
text = "The camera quality is excellent but battery life is poor."
results = analyzer.analyze(text)
```

**How it works:**
1. Uses `yangheng/deberta-v3-base-absa-v1.1` model with text classification pipeline
2. Automatically extracts aspects using spaCy noun chunk extraction
3. Creates text-aspect pairs and feeds them to the model
4. Model predicts sentiment (positive/negative/neutral) and confidence
5. Filters results by confidence threshold (default: 0.5)
6. Returns structured AspectSentiment objects

### Method 3: LLM-Based ABSA

Uses local Llama3 LLM via Ollama:

```python
from src.llm_absa import LLMABSAAnalyzer

# Initialize with Llama3 model
analyzer = LLMABSAAnalyzer(model_name="llama3")

# Analyze text (auto-extracts aspects and sentiments)
text = "The pizza was delicious but the service was terrible."
results = analyzer.analyze(text)

# With temperature control
analyzer = LLMABSAAnalyzer(model_name="llama3", temperature=0.3)
results = analyzer.analyze(text)
```

**How it works:**
1. Constructs a structured prompt instructing the LLM to extract aspects and sentiments
2. Sends request to local Ollama API with specified temperature
3. LLM generates JSON response with aspects, sentiments, and confidence scores
4. Parses and validates JSON response
5. Returns structured AspectSentiment objects
6. Focuses on meaningful aspects (quality over quantity)

## Running Tests

Run unit tests using the test runner:

```bash
python run_tests.py
```

Or run specific tests:

```bash
python -m pytest tests/test_absa.py -v
```

Or directly:

```bash
python tests/test_absa.py
```

The test suite includes:
- Basic functionality tests for all three models
- Edge case handling tests
- API consistency tests
- Real Amazon review processing tests

## Jupyter Notebooks

### Exploration Notebook

Explore test data and basic functionality:

```bash
jupyter notebook notebooks/exploration.ipynb
```

### Comparison Notebook

Compare all three implementations on real Amazon reviews:

```bash
jupyter notebook notebooks/comparison.ipynb
```

This notebook includes:
- Comparison on 15 real Amazon product reviews
- Three difficulty categories (simple, complex, edge cases)
- Detailed statistics and visualizations
- Sentiment distribution analysis
- Performance comparison charts
- Model strengths and weaknesses analysis

## API Documentation

### Base Classes

#### `AspectSentiment`
Data class representing an aspect-sentiment pair.

**Attributes:**
- `aspect` (str): The aspect/feature mentioned
- `sentiment` (str): Sentiment label ('positive', 'negative', 'neutral')
- `confidence` (float): Confidence score (0.0 to 1.0)
- `text_span` (tuple, optional): (start, end) position in original text

#### `ABSAAnalyzer`
Base class for all ABSA implementations.

**Methods:**
- `analyze(text: str) -> List[AspectSentiment]`: Analyze text and extract aspect-sentiment pairs

### Implementations

1. **LexiconABSA**: Lexicon-based implementation using spaCy + VADER
2. **PipelineConcept_ABSA**: Transformer-based using DeBERTa v3 with pipeline
3. **LLMABSAAnalyzer**: LLM-based using Ollama Llama3

## Design Decisions

### Why Three Approaches?

1. **Lexicon-Based**: Fast and lightweight, works offline, good for simple cases
2. **Transformer-Based**: Best balance of accuracy and speed, handles context well
3. **LLM-Based**: Most flexible, can handle complex scenarios with few-shot learning

### Unified API

All implementations follow the same interface to allow easy comparison and switching between methods.

### Modular Design

Each component is separated into its own module for maintainability and testing.

## Performance Comparison

### Quantitative Results (from comparison.ipynb on 15 Amazon reviews)

| Model | Total Aspects | Avg/Review | Positive | Negative | Neutral | Extraction Style |
|-------|---------------|------------|----------|----------|---------|------------------|
| Lexicon | 211 | 14.07 | 56 (26.5%) | 26 (12.3%) | 129 (61.1%) | Comprehensive |
| Transformer | 140 | 9.33 | 68 (48.6%) | 27 (19.3%) | 45 (32.1%) | Balanced |
| LLM | 45 | 3.00 | 28 (62.2%) | 11 (24.4%) | 6 (13.3%) | Focused |

### Qualitative Comparison

| Method | Speed | Precision | Coverage | Resource Usage | Offline Support |
|--------|-------|-----------|----------|----------------|-----------------|
| Lexicon | ⚡ Very Fast | Medium (over-extracts) | High | 💚 Low | ✅ Yes |
| Transformer | ⚡ Fast | High (balanced) | Good | 💛 Medium | ✅ Yes (after download) |
| LLM | 🐌 Slow | Very High (selective) | Lower | 💔 High | ✅ Yes (with Ollama) |

## Strengths and Weaknesses

### Lexicon-Based (VADER + spaCy)
**Strengths:**
- ✅ Very fast execution (~0.01s per review)
- ✅ Low resource requirements (CPU only)
- ✅ No model download needed
- ✅ Works completely offline
- ✅ Deterministic results
- ✅ High coverage (finds many aspects)

**Weaknesses:**
- ❌ Over-extraction (detects 4.7x more aspects than LLM)
- ❌ High neutral classification (61.1% - struggles with intensity)
- ❌ Context-blind (misses implicit sentiments)
- ❌ Performance degrades on complex/edge cases
- ❌ Less accurate on nuanced sentences

**Best for:** Fast baseline, aspect discovery, batch processing, offline systems

### Transformer-Based (DeBERTa v3)
**Strengths:**
- ✅ Balanced aspect detection (not too many, not too few)
- ✅ Best sentiment distribution (48.6% pos, 19.3% neg, 32.1% neutral)
- ✅ Consistent across difficulty levels
- ✅ Context-aware within sentences
- ✅ Pre-trained specifically for ABSA
- ✅ No external API dependencies

**Weaknesses:**
- ❌ Requires model download (~400MB)
- ❌ Slower than lexicon (but still fast)
- ❌ GPU recommended for optimal performance
- ❌ May miss some implicit aspects
- ❌ Truncation warnings on very long texts

**Best for:** Production systems, balanced accuracy, real-time applications, API endpoints

### LLM-Based (Ollama Llama3)
**Strengths:**
- ✅ Highest precision (focuses on meaningful aspects)
- ✅ Strong sentiment polarization (62.2% pos, 24.4% neg - confident)
- ✅ Best at understanding implicit sentiments
- ✅ Handles complexity well
- ✅ Most human-like interpretation
- ✅ No fine-tuning needed

**Weaknesses:**
- ❌ Lowest coverage (detects fewest aspects)
- ❌ Slowest inference time (~2-5s per review)
- ❌ Requires Ollama service running
- ❌ Highest computational cost
- ❌ Non-deterministic (may vary between runs)
- ❌ May miss edge aspects

**Best for:** Deep analysis, quality over quantity, user-facing apps, complex reviews

## Use Case Recommendations

### By Requirement
- **Real-time applications** → Transformer-based (best balance)
- **Production systems** → Transformer-based (consistent + accurate)
- **Research/Prototyping** → LLM-based (flexible + deep analysis)
- **Batch processing (millions of reviews)** → Lexicon-based (fastest)
- **Offline systems** → Lexicon or Transformer (no API needed)
- **Complex domain-specific texts** → LLM-based (best context understanding)
- **Cost-sensitive applications** → Lexicon (zero cost) or Transformer (one-time download)
- **Quality-critical applications** → LLM-based (highest precision)

### By Performance Needs
- **Need speed?** → Lexicon with post-filtering
- **Need balance?** → Transformer (recommended)
- **Need quality?** → LLM with result caching

### Ensemble Approach (Best of All)
For optimal results, combine approaches:
1. Use **Lexicon** for fast pre-filtering and aspect discovery
2. Use **Transformer** as primary classifier (60% weight)
3. Use **LLM** for quality checks and edge cases (30% weight)
4. Implement confidence-based selection (use LLM when Transformer confidence < 0.7)

## Dependencies

### Core Dependencies
- `spacy>=3.8.7`: NLP processing and aspect extraction
- `vaderSentiment>=3.3.2`: Sentiment lexicon for Lexicon-based method
- `transformers>=4.48.0`: HuggingFace models and pipelines
- `torch>=2.5.1`: PyTorch backend for transformers
- `ollama>=0.4.9`: Local LLM interface for Llama3
- `pandas>=2.3.3`: Data manipulation and analysis
- `numpy`: Numerical operations
- `jupyter`: For interactive notebooks
- `matplotlib>=3.10.0`: Plotting and visualizations
- `seaborn>=0.13.2`: Statistical visualizations

### Model Downloads
- spaCy model: `en_core_web_sm` (~12MB)
- Transformer model: `yangheng/deberta-v3-base-absa-v1.1` (~400MB)
- LLM model: `llama3` via Ollama (~4GB)

See [`requirements.txt`](requirements.txt) for complete list with versions.

## Troubleshooting

### spaCy model not found
```bash
python -m spacy download en_core_web_sm
```

### Ollama connection error
Make sure Ollama is running:
```bash
ollama serve
```

### Transformer model download issues
The model will download automatically on first use. If issues occur, download manually:
```python
from transformers import AutoModel
AutoModel.from_pretrained("yangheng/deberta-v3-base-absa-v1.1")
```

## Results and Visualizations

The comparison notebook generates detailed visualizations saved in [`results/`](results/):

1. **`model_aspects_comparison.png`**: Aspect detection comparison across difficulty levels
2. **`sentiment_distribution.png`**: Sentiment breakdown by category and model
3. **`overall_sentiment_comparison.png`**: Overall sentiment totals across all models

### Key Findings from Comparison

- **Lexicon model** detects 4.7x more aspects than LLM, but with higher noise
- **Transformer model** offers best balance with 9.33 avg aspects per review
- **LLM model** is most selective with 3.0 avg aspects per review (highest precision)
- **Sentiment patterns** vary significantly:
  - Lexicon defaults to neutral (61.1%)
  - Transformer is balanced (48.6% positive)
  - LLM is polarized (62.2% positive, confident predictions)

See [`notebooks/comparison.ipynb`](notebooks/comparison.ipynb) for detailed analysis.

## Future Improvements

- [ ] Create ground truth dataset with manual annotations
- [ ] Implement ensemble voting system
- [ ] Fine-tune DeBERTa on Amazon reviews
- [ ] Add confidence thresholds and filtering
- [ ] Implement aspect deduplication
- [ ] Add support for multiple languages
- [ ] Create REST API for model serving
- [ ] Add batch processing optimization
- [ ] Implement caching for repeated queries

## Course Information

**Course:** Applied Computer Science - Data & AI 6
**Institution:** Karel de Grote Hogeschool
**Academic Year:** 2024-2025

## License

This is an academic project created for educational purposes.

## Acknowledgments

- **spaCy** team for excellent NLP library
- **HuggingFace** for pre-trained transformer models
- **Ollama** for local LLM support and easy inference
- **VADER** sentiment analysis tool
- **Amazon** for review dataset (used for educational purposes)
