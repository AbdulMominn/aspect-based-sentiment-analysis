from pyexpat.errors import messages
from typing import List , Optional
import json

from sympy import false

from src.base import ABSAAnalyzer, AspectSentiment

from ollama import chat

class LLMABSAAnalyzer(ABSAAnalyzer):
    def __init__(self, model_name:str = "llama3"):
        self.model_name = model_name

    def build_prompt(self, text: str, aspects= None, few_shot_examples: Optional[List[dict]] = None) -> str:

        instructions = (
            "You are an AI assistant that extracts aspects from product/restaurant reviews and "
            "labels each aspect with sentiment (positive, negative, or neutral). "
            "Return the result strictly as a JSON array of objects with keys: "
            "aspect (string), sentiment (one of 'positive','negative','neutral'), "
            "confidence (float between 0 and 1). Do not add any other text. No extra words or text simple answer."
        )

        few_shot_input = ""
        if few_shot_examples:
            for ex in few_shot_examples:
                few_shot_input += "\n\nExample review:\n"
                few_shot_input += ex["text"] + "\n"
                few_shot_input += "Example output:\n"
                few_shot_input += json.dumps(ex["labels"], ensure_ascii=False) + "\n"  
                """
                ensure_ascii=False tells Python:
                “Don’t escape non-English letters — keep them as they are.”
                e.g “Café” → “Caf\u00e9” <- we don't want this 
                """

        aspect_part = ""
        if aspects:
            aspect_part = (
                    "Only evaluate the following aspects (label each): " + ", ".join(aspects) + "." 
            )

        prompt = (
            instructions + "\n\n" + few_shot_input + "\n\n" + "Provide JSON for the Text Below Now" + text + aspect_part
        )

        return prompt

    def analyze(self, text: str, aspects=None, few_shot_examples: Optional[List[dict]] = None) -> List[AspectSentiment]:


        prompt = self.build_prompt(text, aspects, few_shot_examples) 
        response = chat(self.model_name, messages=[{"role": "user", "content": prompt}], stream=False)

        try:
            model_text = response["message"]["content"]
        except Exception:
            if isinstance(response, str):  
                model_text = response
            else:
                model_text = str(response) 

        try:
            if model_text.startswith("```json"):
                model_text = model_text[len("```json"):].strip()
            if model_text.endswith("```"):
                model_text = model_text[:-3].strip()
            parsed = json.loads(model_text)
        except json.JSONDecodeError as err:
            raise ValueError(f"Failed to parse JSON from model output: {model_text}") from err


        results: List[AspectSentiment] = []
        for item in parsed:
            aspect = item.get("aspect") or "unknown" 
            sentiment = item.get("sentiment") or "unknown" 
            confidence = float(item.get("confidence", 1.0)) 
            results.append(AspectSentiment(aspect=aspect, sentiment=sentiment, confidence=confidence))

        return results


if __name__ == "__main__":
    analyzer = LLMABSAAnalyzer()
    text = "The pizza was delicious but the service was not good. The ambiance is okay."
    aspects = ["pizza", "service", "ambiance"]
    few_shot_examples = [
        {
            "text": "The pasta was good.",
            "labels": [{"aspect": "pasta", "sentiment": "positive", "confidence": 0.9}]
        },
        {
            "text": "The laptop’s screen is stunning, but the battery life is disappointing and the keyboard feels cheap.",
            "labels": [
                {"aspect": "screen", "sentiment": "positive", "confidence": 0.9},
                {"aspect": "battery life", "sentiment": "negative", "confidence": 0.85},
                {"aspect": "keyboard", "sentiment": "negative", "confidence": 0.8}
            ]
        },
        {
            "text": "Oh fantastic, my flight got delayed again. Just what I needed.",
            "labels": [
                {"aspect": "flight", "sentiment": "negative", "confidence": 0.9}
            ]
        }

    ]
    output = analyzer.analyze(text, aspects, few_shot_examples)

    print("Aspect-based Results:")
    for r in output:
        print(f"Aspect: {r.aspect:10} | Sentiment: {r.sentiment:8} | Confidence: {r.confidence}")



