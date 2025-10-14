from pyexpat.errors import messages
from typing import List , Optional
import json

from sympy import false

from src.base import ABSAnalyzer, AspectSentiment

from ollama import chat

class LLMABSAAnalyzer(ABSAnalyzer):
    def __init__(self, model_name:str = "gemma3"):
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
                few_shot_input += json.dumps(ex["labels"], ensure_ascii=False) + "\n"  # json.dumps takes a Python object (like a list or dictionary) and converts it into a JSON-formatted string.
                """
                ensure_ascii=False tells Python:
                “Don’t escape non-English letters — keep them as they are.”
                e.g “Café” → “Caf\u00e9” <- we don't want this 
                """

        aspect_part = ""
        if aspects:
            aspect_part = (
                    "Only evaluate the following aspects (label each): " + ", ".join(aspects) + "." # joins both aspects like food, service
            )

        prompt = (
            instructions + "\n\n" + few_shot_input + "\n\n" + "Provide JSON for the Text Below Now" + text + aspect_part
        )

        return prompt

    def analyze(self, text: str, aspects=None, few_shot_examples: Optional[List[dict]] = None) -> List[AspectSentiment]:


        prompt = self.build_prompt(text, aspects, few_shot_examples) # prompt building
        response = chat(self.model_name, messages=[{"role": "user", "content": prompt}], stream=False)
        # above is a way to chat to the model as mentioned here -> https://github.com/ollama/ollama-python

        try:
            model_text = response["message"]["content"]
        except Exception:
            if isinstance(response, str):  # checks if the returned output is a string or not
                model_text = response
            else:
                model_text = str(response) # converts to string if not

# to verify if the model returned JSON output
        try:
            if model_text.startswith("```json"): # i encountered an error where model was returning the output like that so had to remove the leading and ends ones
                model_text = model_text[len("```json"):].strip()
            if model_text.endswith("```"):
                model_text = model_text[:-3].strip()
            parsed = json.loads(model_text)
        except json.JSONDecodeError as err:
            raise ValueError(f"Failed to parse JSON from model output: {model_text}") from err


        results: List[AspectSentiment] = []
        for item in parsed:
            aspect = item.get("aspect") or "unknown" # unknown assigned if no value from the system/model
            sentiment = item.get("sentiment") or "unknown" # same as above for unknown
            confidence = float(item.get("confidence", 1.0)) # 1.0 is there so that if the system doesn't provide us with a value default is going to be assigned
            results.append(AspectSentiment(aspect=aspect, sentiment=sentiment, confidence=confidence))

        return results



