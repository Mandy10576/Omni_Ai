"""LLM-as-judge metrics (the same ideas RAGAS uses, implemented by hand so you can see how they work):
- faithfulness      : what fraction of the answer's claims are supported by the retrieved context?
- answer relevance  : does the answer actually address the question?
- correctness       : does it match a reference answer (when your dataset has one)?
Unsupported claims = detected hallucinations."""
from pydantic import BaseModel, Field

from app.services import llm_services

JUDGE_SYSTEM = "You are a meticulous, impartial evaluator of AI answers. Judge only from the given material."


class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    evidence: str


class FaithfulnessJudgement(BaseModel):
    claims: list[ClaimCheck]


class ScoreJudgement(BaseModel):
    score: int = Field(ge=1, le=5)
    reason: str


async def faithfulness(answer: str, contexts: list[str]) -> dict:
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    prompt = (
        f"Context:\n{ctx}\n\nAnswer to check:\n{answer}\n\n"
        "Break the answer into atomic factual claims. For each claim say whether the CONTEXT supports it "
        "(supported=true only if the context states or clearly implies it). Quote short evidence or say 'none'."
    )
    result, _ = await llm_services.generate_structured(prompt, FaithfulnessJudgement, JUDGE_SYSTEM)
    claims = result.claims
    score = (sum(c.supported for c in claims) / len(claims)) if claims else 1.0
    return {
        "score": round(score, 3),
        "claims": [c.model_dump() for c in claims],
        "hallucinated_claims": [c.claim for c in claims if not c.supported],
    }


async def answer_relevance(question: str, answer: str) -> dict:
    prompt = (
        f"Question: {question}\nAnswer: {answer}\n\n"
        "Score 1-5 how directly and completely the answer addresses the question "
        "(5 = fully on-topic and complete, 1 = off-topic or a refusal)."
    )
    result, _ = await llm_services.generate_structured(prompt, ScoreJudgement, JUDGE_SYSTEM)
    return {"score": result.score, "normalized": round((result.score - 1) / 4, 3), "reason": result.reason}


async def correctness(question: str, answer: str, expected: str) -> dict:
    prompt = (
        f"Question: {question}\nReference answer: {expected}\nCandidate answer: {answer}\n\n"
        "Score 1-5 how well the candidate agrees with the reference in meaning (5 = same facts, 1 = contradicts)."
    )
    result, _ = await llm_services.generate_structured(prompt, ScoreJudgement, JUDGE_SYSTEM)
    return {"score": result.score, "normalized": round((result.score - 1) / 4, 3), "reason": result.reason}
