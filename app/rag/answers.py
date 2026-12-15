import re
from abc import ABC, abstractmethod

from app.schemas import RetrievedChunk


_INBOX = r"\b(?:e-?mail|inbox|mailbox)\b"
_INBOX_UNAVAILABLE = re.compile(
    rf"\b(?:can(?:'t|not)|could(?:n't| not)|unable to|no longer (?:can|have)|"
    rf"(?:don't|do not) have|lost|without)\b[^.!?;]{{0,60}}{_INBOX}"
)
_RESET_REQUEST = re.compile(
    r"\b(?:reset|verification) codes?\b|\b(?:password reset|reset (?:my |the )?password|"
    r"(?:recover|recovery for) (?:my |the )?account|account recovery)\b"
)
_EMAIL_CODE_DELIVERY = re.compile(
    rf"\bcodes? (?:is sent|are sent|sent|go|goes) to\b[^.!?;]{{0,60}}{_INBOX}"
)
_ALTERNATE_RECOVERY_STEP = re.compile(
    r"(?:^|,\s*)(?:(?:use|enter)\s+(?:an? |your )?(?:backup|recovery) codes?\b|"
    r"(?:open|select|choose)\s+(?:the )?account recovery\b|"
    r"verify (?:your )?identity (?:with|using)\b)"
)


def evidence_gap(question: str, chunks: list[RetrievedChunk]) -> str | None:
    # The offline provider can't infer arbitrary intent. Check explicit blocked
    # reset prerequisites against procedures in the retrieved text, not its score.
    question = question.casefold().replace("’", "'")
    if not (_RESET_REQUEST.search(question) and _INBOX_UNAVAILABLE.search(question)):
        return None

    docs = [chunk.text.casefold().replace("’", "'") for chunk in chunks]
    for text in docs:
        for sentence in re.split(r"(?<=[.!?;])\s+", text):
            if (
                _INBOX_UNAVAILABLE.search(sentence)
                and _ALTERNATE_RECOVERY_STEP.search(sentence)
            ):
                return None
    if any(_EMAIL_CODE_DELIVERY.search(text) for text in docs):
        return (
            "The docs explain where the reset code is sent, but don’t provide a "
            "recovery path for customers who can’t access that inbox."
        )
    return (
        "The retrieved docs don’t explain how to recover the account "
        "without access to its email inbox."
    )


class AnswerProvider(ABC):
    @abstractmethod
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str: ...


class ContextAnswerProvider(AnswerProvider):
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "I don't have enough information in the knowledge base to answer that."
        excerpts = " ".join(chunk.text for chunk in chunks[:3])
        return f"Based on the support knowledge base: {excerpts}"


class OpenAIAnswerProvider(AnswerProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout_seconds: float = 30,
        max_retries: int = 1,
        max_output_tokens: int = 500,
    ):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self.model = model
        self.max_output_tokens = max_output_tokens

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        context = "\n\n".join(
            f"[{index + 1}] {chunk.text}" for index, chunk in enumerate(chunks)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_completion_tokens=self.max_output_tokens,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer only from the supplied context. "
                        "Say when context is insufficient."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        return response.choices[0].message.content or ""
