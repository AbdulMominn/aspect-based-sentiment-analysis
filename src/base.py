from dataclasses import dataclass
from typing import List,Tuple

@dataclass
class AspectSentiment:
    aspect:str
    sentiment:str
    confidence:float
    text_span:Tuple[int,int] | None = None

class ABSAnalyzer:
    def analyze(self,text:str)->List[AspectSentiment]:
        raise NotImplementedError