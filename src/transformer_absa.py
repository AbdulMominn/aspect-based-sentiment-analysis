
from typing import List, Optional   
import re
from typing_extensions import OrderedDict                           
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
    def __init__(
        self,
        model_name: str = "yangheng/deberta-v3-base-absa-v1.1",
        device: Optional[torch.device] = None,
        confidence_threshold: float = 0.5,
        max_candidates: int = 30,
    ):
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
        self.id2label = {int(k): v.lower() for k, v in cfg.items()} if cfg else {0: "negative", 1: "neutral", 2: "positive"}

        try:
            self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        except Exception:
            self.nlp = None  

        self.confidence_threshold = float(confidence_threshold)
        self.max_candidates = int(max_candidates)

        self._stop_phrases = set("""
            thing things stuff kind kinds type types one ones someone something anything everything
            time times way ways lot lots part parts place places
        """.split())


    def _clean_text(self, text: str) -> str:
        text = re.sub(r"<[^>]+>", " ", text)       # <br/>, <…> gibi
        text = text.replace("&nbsp;", " ")
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _norm(self, s: str) -> str:
        s = s.lower().strip()
        s = re.sub(r"[^\w\s&'-]+", "", s)
        s = re.sub(r"\s+", " ", s)
        return s

    def _chunk_surface(self, chunk) -> str:
        toks = [t.text for t in chunk if not t.is_stop and t.pos_ != "DET"]
        txt = " ".join(toks).strip()
        return txt if txt else chunk.text.strip()

    def _is_junky(self, s: str) -> bool:
        if not s:
            return True
        if any(ch in s for ch in "<>/"):
            return True
        if s.isdigit():
            return True
        if len(s) <= 1:
            return True
        if s in self._stop_phrases:
            return True
        if len(s.split()) == 1 and len(s) <= 2:
            return True
        return False

    def _dedupe_and_cover_longest(self, spans: List[tuple]) -> List[str]:
 
        spans.sort(key=lambda x: (x[3] - x[2]), reverse=True)
        kept, used_ranges, seen_norms = [], [], set()
        for surf, norm, s, e in spans:
            if norm in seen_norms:
                continue
            if any(not (e <= rs or s >= re) for (rs, re) in used_ranges):
                continue
            kept.append(surf)
            used_ranges.append((s, e))
            seen_norms.add(norm)
            if len(kept) >= self.max_candidates:
                break
        return kept


    def _extract_candidates(self, text: str) -> List[str]:
        txt = self._clean_text(text)

        if self.nlp:
            doc = self.nlp(txt)
            spans = []
            for nc in doc.noun_chunks:
                if nc.root.pos_ == "PRON":
                    continue
                surf = self._chunk_surface(nc)
                if not surf or len(surf.split()) > 4:
                    continue
                norm = self._norm(surf)
                if not norm or self._is_junky(norm):
                    continue
                spans.append((surf, norm, nc.start_char, nc.end_char))
            if not spans:
                toks = [t.text for t in doc if t.pos_ == "NOUN" and not t.is_stop and len(t.text) > 1]
                toks = [t for t in toks if not self._is_junky(self._norm(t))]
                toks = list(OrderedDict((self._norm(t), t) for t in toks).values())
                return toks[: self.max_candidates]
            return self._dedupe_and_cover_longest(spans)

        raw = re.findall(
            r"\b[A-Za-z][A-Za-z0-9&\-']{1,30}(?:\s+[A-Za-z0-9&\-']{1,30}){0,3}\b",
            txt,
        )
        raw = [r.strip() for r in raw if not self._is_junky(self._norm(r))]
        return list(OrderedDict((self._norm(r), r) for r in raw).values())[: self.max_candidates]


    def _classify_aspect(self, text: str, aspect: str) -> AspectSentiment:
        encoded = self.tokenizer(text, aspect, return_tensors="pt", truncation=True, padding=True)
        for k, v in encoded.items():
            encoded[k] = v.to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            pred_id = int(probs.argmax())
            label = self.id2label.get(pred_id, str(pred_id))
            confidence = float(probs[pred_id])

        start = text.lower().find(aspect.lower())
        span = (start, start + len(aspect)) if start != -1 else None

        return AspectSentiment(aspect=aspect, sentiment=label, confidence=confidence, text_span=span)


    def analyze(self, text: str, aspects: Optional[List[str]] = None) -> List[AspectSentiment]:
        if aspects is None:
            aspects = self._extract_candidates(text)

        uniq, seen = [], set()
        for a in aspects:
            n = self._norm(a)
            if n and n not in seen:
                seen.add(n)
                uniq.append(a)
        aspects = uniq

        results: List[AspectSentiment] = []
        for a in aspects:
            res = self._classify_aspect(text, a)
            if res.confidence >= self.confidence_threshold:
                results.append(res)
        return results

if __name__ == "__main__":

    
    analyzer = PipelineConcept_ABSA()
    text = "The pizza was delicious but the service was not good. The ambiance is okay."
    output = analyzer.analyze(text)

    print("Aspect-based Results:")
    for r in output:
        print(f"Aspect: {r.aspect:10} | Sentiment: {r.sentiment:8} | Confidence: {r.confidence}")