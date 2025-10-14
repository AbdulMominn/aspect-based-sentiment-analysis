import re
from typing import Optional, List

import spacy
import torch
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from src.base import ABSAnalyzer, AspectSentiment



"""
Method 1: 
We used the pipeline to use the model.
its simple and easier than the other method (which is without using pipeline, shows us what happens under the hood -> might be below commented out if not 
removed)

1. Here we extract the model using pipeline(deberta-v3-base-absa-v1.1 by yangheng) Hugging Face
2. made an analyze method which uses model with and without aspects as shown below 
3. With aspects i gives the score for each aspect 
4. Without aspects it gives the score of the whole general sentence/text.
5. Send data/results neatly to AspectSentiment class.
6. test file prints out the result for this method. 

Done!
"""


class HuggingFaceABSAAnalyzer(ABSAnalyzer):
    def __init__(self, model_name="yangheng/deberta-v3-base-absa-v1.1"):
        print(f"Loading model: {model_name}")
        self.model = pipeline("text-classification", model=model_name)

    def analyze(self, text: str, aspects=None):
        results = []

        if aspects:
            for aspect in aspects:
                output = self.model(text, text_pair=aspect)
                label = output[0]['label']
                score = output[0]['score']
                results.append(AspectSentiment(aspect, label, float(score)))
        else:
            output = self.model(text)
            for res in output:
                results.append(AspectSentiment("general", res['label'], float(res['score'])))

        return results


"""
Method 2: 
This is just for grasping the concept that what is pipeline actually doing for us.
Saw this online and tried chatgpt to understand each line. (Might remove if needed)
"""

class PipelineConcept_ABSA(ABSAnalyzer):

    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1", device: Optional[torch.device] = None):
        # device selection: try CUDA -> MPS (Apple) -> CPU
        if device is None:
            if torch.cuda.is_available():  # is there an NVIDIA GPU?
                device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():  # Apple MPS (M1/M2/M4, etc.)
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = device  # store device to move tensors/models later

        # load tokenizer (converts text -> token ids) for the chosen model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # load model (sequence classification head)
        # AutoModelForSequenceClassification gives logits for classes.
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        # move the model to the chosen device (MPS/CUDA/CPU)
        self.model.to(self.device)
        # evaluation mode (disables dropout, batchnorm behaviors that are only for training)
        self.model.eval()

        # try to read the model's id2label (mapping of class id -> label string)
        # many HF models include model.config.id2label; if present we normalize to lowercase.
        cfg = getattr(self.model.config, "id2label", None)
        if cfg:
            # ensure keys are ints and values lowercase strings
            self.id2label = {int(k): v.lower() for k, v in cfg.items()}
        else:
            # fallback: many ABSA classifiers use 0=negative,1=neutral,2=positive
            self.id2label = {0: "negative", 1: "neutral", 2: "positive"}

        # try to load spaCy English model for nicer candidate aspect extraction
        if spacy is not None:
            try:
                # this will raise if en_core_web_sm is not installed
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                self.nlp = None
        else:
            self.nlp = None

    def _extract_candidates(self, text: str) -> List[str]:
        """
        Extract candidate aspect terms from text.
        Prefer spaCy noun-chunks when available; otherwise fallback to a simple regex heuristic.
        """
        if self.nlp:
            # use spaCy noun chunks (phrases that often represent aspects)
            doc = self.nlp(text)
            candidates = set()
            for chunk in doc.noun_chunks:
                # skip pronouns and very short chunks
                if len(chunk.text.strip()) > 1 and chunk.root.pos_ != "PRON":
                    candidates.add(chunk.text.strip())
            return list(candidates)

        # regex fallback (very naive): select words/phrases that look like nouns or nouns-with-dash
        words = re.findall(r"\b[A-Za-z][A-Za-z0-9&\-']{1,30}\b", text)
        # keep unique preserving first-order appearance
        seen = {}
        for w in words:
            if len(w) > 2 and w.lower() not in seen:
                seen[w.lower()] = w  # store original casing
        return list(seen.values())

    def _classify_aspect(self, text: str, aspect: str) -> AspectSentiment:
        """
        Classify sentiment for a single (text, aspect) pair.
        Most ABSA models expect the aspect as the `text_pair` or otherwise provided as part
        of the input; the tokenizer supports `text_pair=aspect` which covers that format.
        """
        # encode text + aspect as a pair. truncation=True protects against too-long inputs.
        encoded = self.tokenizer(text, aspect, return_tensors="pt", truncation=True, padding=True)

        # move encoded inputs to the same device as model
        for k, v in encoded.items():
            encoded[k] = v.to(self.device)

        # forward pass with no gradient calculation (inference)
        with torch.no_grad():
            outputs = self.model(**encoded)  # ModelOutput containing logits
            logits = outputs.logits  # raw scores for each class
            # softmax to get probabilities, then convert to numpy on CPU
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_id = int(probs.argmax())  # index of the predicted class
            label = self.id2label.get(pred_id, str(pred_id))  # map id -> label string
            confidence = float(probs[pred_id])  # probability for chosen class

        # attempt to find the aspect substring in the original text to compute a text span
        start = text.lower().find(aspect.lower())
        span = (start, start + len(aspect)) if start != -1 else None

        # pack result into AspectSentiment dataclass
        return AspectSentiment(aspect=aspect, sentiment=label, confidence=confidence, text_span=span)

    def analyze(self, text: str, aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        """
        Analyze the text. If `aspects` are provided, classify each; otherwise, extract candidate
        aspects automatically (spaCy or regex fallback) and classify each candidate.
        """
        if aspects is None:
            aspects = self._extract_candidates(text)

        results: List[AspectSentiment] = []
        # classify each candidate aspect
        for a in aspects:
            res = self._classify_aspect(text, a)
            results.append(res)
        return results