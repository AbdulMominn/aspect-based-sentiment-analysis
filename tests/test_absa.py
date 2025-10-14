from src.transformer_absa import HuggingFaceABSAAnalyzer , PipelineConcept_ABSA
from src.llm_absa import LLMABSAAnalyzer
from src.lexicon_absa import LexiconABSA

"just added to ignore a UserWarning"
import warnings
warnings.filterwarnings("ignore", category=UserWarning)



if __name__ == "__main__":
    analyzer = LLMABSAAnalyzer()
    text = "The pizza was delicious but the service was terrible."
    aspects = ["pizza", "service"]
    few_shot_examples = [
    {
        "text": "The pasta was creamy and delicious, but the service was painfully slow.",
        "labels": [
            {"aspect": "pasta", "sentiment": "positive", "confidence": 0.95},
            {"aspect": "service", "sentiment": "negative", "confidence": 0.90}
        ]
    },
    {
        "text": "The battery life is impressive, though the screen feels a bit dim in sunlight.",
        "labels": [
            {"aspect": "battery life", "sentiment": "positive", "confidence": 0.95},
            {"aspect": "screen", "sentiment": "negative", "confidence": 0.80}
        ]
    }
]
    results = analyzer.analyze(text, aspects , few_shot_examples)


# For printing results in a clean format
    for r in results:
        print(f"Aspect: {r.aspect} | Sentiment: {r.sentiment} | Confidence: {r.confidence:.2f}")
