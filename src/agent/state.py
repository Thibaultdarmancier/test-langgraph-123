from typing import List
from typing_extensions import TypedDict


class AgentState(TypedDict):
    question: str
    documents: List[str]
    answer: str