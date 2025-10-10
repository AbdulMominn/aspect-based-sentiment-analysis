# SIMPLE ASPECT-BASED ANALYSIS (spaCy + VADER)
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class AspectSentiment:
    aspect: str
    sentiment: str
    confidence: float
    text_span: Optional[Tuple[int, int]] = None

class LexiconABSA:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.vader = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> List[AspectSentiment]:
        doc = self.nlp(text)
        results = []

        for sent in doc.sents:
            for token in sent:
                if token.pos_ in {"NOUN", "PROPN"}:
                    aspect = token.lemma_.lower()

                    # 🔹 New: take 5 words before and 5 words after the aspect
                    start = max(0, token.i - 5)
                    end = min(len(doc), token.i + 6)
                    window_text = doc[start:end].text

                    # Calculate sentiment only for this local context
                    score = self.vader.polarity_scores(window_text)["compound"]

                    # Score → label
                    if score > 0.05:
                        sentiment = "positive"
                    elif score < -0.05:
                        sentiment = "negative"
                    else:
                        sentiment = "neutral"

                    confidence = round(0.5 + abs(score) * 0.5, 2)
                    results.append(
                        AspectSentiment(
                            aspect=aspect,
                            sentiment=sentiment,
                            confidence=confidence,
                            text_span=(token.idx, token.idx + len(token.text)),
                        )
                    )

        return results


# 🔹 Quick test
if __name__ == "__main__":
    analyzer = LexiconABSA()
    text = "The pizza was delicious but the service was not good. The ambiance is okay."
    output = analyzer.analyze(text)

    print("📊 Aspect-based Results:")
    for r in output:
        print(f"Aspect: {r.aspect:10} | Sentiment: {r.sentiment:8} | Confidence: {r.confidence}")
