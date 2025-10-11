from src.transformer_absa import HuggingFaceABSAAnalyzer , PipelineConcept_ABSA
from src.lexicon_absa import LexiconABSA

"just added to ignore a UserWarning"
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


if __name__ == "__main__":
    analyzer = HuggingFaceABSAAnalyzer()
    text = "The pizza was delicious but the service was terrible."
    aspects = ["pizza", "service"]
    results = analyzer.analyze(text, aspects)

    for r in results:
        print(f"Aspect: {r.aspect} | Sentiment: {r.sentiment} | Confidence: {r.confidence:.2f}")
