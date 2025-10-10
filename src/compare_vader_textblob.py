from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd

# Load sentiment analyzers
vader = SentimentIntensityAnalyzer()

# Sample sentences (a few examples from your dataset)
texts = [
    "The pizza was delicious but the service was not good.",
    "Battery life is terrible.",
    "Camera quality is amazing!",
    "The price is a bit high but acceptable.",
    "Not bad at all.",
]

rows = []
for t in texts:
    # VADER score
    v_score = vader.polarity_scores(t)["compound"]

    # TextBlob score
    tb = TextBlob(t)
    t_score = tb.sentiment.polarity

    # Simple labeling (positive / negative / neutral)
    def label(x):
        if x > 0.05:
            return "positive"
        elif x < -0.05:
            return "negative"
        else:
            return "neutral"

    rows.append({
        "text": t,
        "vader_score": v_score,
        "vader_label": label(v_score),
        "textblob_score": t_score,
        "textblob_label": label(t_score),
    })

df = pd.DataFrame(rows)
print(df)

# Statistical comparison
same_label_ratio = (df["vader_label"] == df["textblob_label"]).mean()
print(f"\nSame label ratio: {same_label_ratio*100:.1f}%")
