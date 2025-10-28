
from typing import List, Optional   
import re                           
import spacy
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from src.base import ABSAAnalyzer, AspectSentiment

"""
HuggingFace-based ABSA analyzer (Method 1).

This file keeps a small, simple wrapper around the Hugging Face pipeline for
aspect-based sentiment classification. The previous "Method 2" (a manual
tokenizer/model implementation used for demonstration) was removed to keep the
module concise and focused on the pipeline-based analyzer.
"""


class HuggingFaceABSAAnalyzer(ABSAAnalyzer):
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1"):
        print(f"Loading model: {model_name}")
        self.model = pipeline("text-classification", model=model_name)

    def analyze(self, text: str, aspects=None):
        results = []

        if aspects:
            for aspect in aspects:
                output = self.model(text, text_pair=aspect)
                label = output[0]["label"]
                score = output[0]["score"]
                results.append(AspectSentiment(aspect, label, float(score)))
        else:
            output = self.model(text)
            for res in output:
                results.append(AspectSentiment("general", res["label"], float(res["score"])))

        return results


"""
Method 2: 
This is just for grasping the concept that what is pipeline actually doing for us.
Saw this online and tried chatgpt to understand each line. (Might remove if needed)
"""

class PipelineConcept_ABSA(ABSAAnalyzer):

    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1", device: Optional[torch.device] = None):
        if device is None:
            if torch.cuda.is_available():  
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = device 

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        cfg = getattr(self.model.config, "id2label", None)
        if cfg:
            self.id2label = {int(k): v.lower() for k, v in cfg.items()}
        else:
            self.id2label = {0: "negative", 1: "neutral", 2: "positive"}

        if spacy is not None:
            try:
                # this will raise if en_core_web_sm is not installed
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                self.nlp = None
        else:
            self.nlp = None

    def _extract_candidates(self, text: str) -> List[str]:
        if self.nlp:
            doc = self.nlp(text)
            candidates = set()
            for chunk in doc.noun_chunks:
                if len(chunk.text.strip()) > 1 and chunk.root.pos_ != "PRON":
                    candidates.add(chunk.text.strip())
            return list(candidates)

        words = re.findall(r"\b[A-Za-z][A-Za-z0-9&\-']{1,30}\b", text)
        seen = {}
        for w in words:
            if len(w) > 2 and w.lower() not in seen:
                seen[w.lower()] = w  
        return list(seen.values())

    def _classify_aspect(self, text: str, aspect: str) -> AspectSentiment:
        encoded = self.tokenizer(text, aspect, return_tensors="pt", truncation=True, padding=True)

        for k, v in encoded.items():
            encoded[k] = v.to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded) 
            logits = outputs.logits  
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_id = int(probs.argmax())  
            label = self.id2label.get(pred_id, str(pred_id))  
            confidence = float(probs[pred_id])  

        start = text.lower().find(aspect.lower())
        span = (start, start + len(aspect)) if start != -1 else None

        return AspectSentiment(aspect=aspect, sentiment=label, confidence=confidence, text_span=span)

    def analyze(self, text: str, aspects: Optional[List[str]] = None) -> List[AspectSentiment]:

        if aspects is None:
            aspects = self._extract_candidates(text)

        results: List[AspectSentiment] = []
        for a in aspects:
            res = self._classify_aspect(text, a)
            results.append(res)
        return results

if __name__ == "__main__":

    
    analyzer = PipelineConcept_ABSA()
    text = "The pizza was delicious but the service was not good. The ambiance is okay."
    output = analyzer.analyze(text)

    print("Aspect-based Results:")
    for r in output:
        print(f"Aspect: {r.aspect:10} | Sentiment: {r.sentiment:8} | Confidence: {r.confidence}")