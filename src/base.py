from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class AspectSentiment:
    aspect: str  
    sentiment: str 
    confidence: float  
    text_span: Optional[Tuple[int, int]] = None 


class ABSAAnalyzer:

    def analyze(self, text: str) -> List[AspectSentiment]:
        raise NotImplementedError