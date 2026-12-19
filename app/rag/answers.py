import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from textwrap import shorten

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
_SUPPORT_ACTION = re.compile(
    r"(?:^|[.!?]\s*)(?:(?:can|could|would|will) you (?:please )?|please )"
    r"(?P<verb>approve|cancel|change|correct|fix|issue|move|refund|reissue|"
    r"replace|reschedule|reverse|send|ship|update|waive)\s+(?P<object>[^.!?\n]+)",
    re.IGNORECASE,
)
_INFORMATION_TO_SEND = re.compile(
    r"(?:me |us )?(?:(?:a|the|some) )?"
    r"(?:directions|guidance|information|instructions|link|steps|details)\b",
    re.IGNORECASE,
)
_REFUND_REFERENCE = re.compile(r"\b(?:my|our|this|the) refund\b")
_REFUND_POSTING = re.compile(
    r"\b(?:post(?:s|ed|ing)?|credited|land|show up|come through|"
    r"hit (?:my|our|the) (?:bank|card|account)|receive (?:my|our|this|the) refund)\b"
)
_TIMING_QUESTION = re.compile(r"\b(?:when|what (?:date|day)|how long|posting date|eta)\b")
_TIMING_COMMITMENT = re.compile(
    r"\b(?:will|can i expect|is it going to)\b.*\b(?:by|before|today|tomorrow|within)\b"
)
_GENERAL_TIMELINE = re.compile(r"\b(?:usually|typically|normally|on average|in general)\b")


def _refund_timing_gap(question: str, chunks: list[RetrievedChunk]) -> str | None:
    if not _REFUND_REFERENCE.search(question):
        return None
    # Tie timing intent to the posting event in the same clause. A policy's
    # typical timeline cannot verify a particular bank transaction.
    for clause in re.split(r"[.!?;\n]", question):
        if not _REFUND_POSTING.search(clause):
            continue
        if _TIMING_COMMITMENT.search(clause) or (
            _TIMING_QUESTION.search(clause) and not _GENERAL_TIMELINE.search(clause)
        ):
            missing = "when your bank will post this specific refund."
            if any(re.search(r"\brefunds?\b", chunk.text, re.IGNORECASE) for chunk in chunks):
                return f"The docs describe the refund process but don’t establish {missing}"
            return f"The retrieved docs don’t establish {missing}"
    return None


def _support_action_gap(question: str) -> str | None:
    for match in _SUPPORT_ACTION.finditer(question):
        verb, target = match.group("verb", "object")
        if verb.casefold() == "send" and _INFORMATION_TO_SEND.match(target):
            continue
        # A general policy can't confirm whether support can perform an
        # operation on the customer's specific case.
        action = shorten(f"{verb.casefold()} {target}", width=140, placeholder="…")
        return (
            "The retrieved docs don’t establish whether support can take the requested "
            f"action in this case: “{action}”."
        )
    return None


def evidence_gap(question: str, chunks: list[RetrievedChunk]) -> str | None:
    # The offline provider can't infer arbitrary intent. Check explicit blocked
    # reset prerequisites against procedures in the retrieved text, not its score.
    normalized = question.casefold().replace("’", "'")
    if not (_RESET_REQUEST.search(normalized) and _INBOX_UNAVAILABLE.search(normalized)):
        return _support_action_gap(question) or _refund_timing_gap(normalized, chunks)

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


@dataclass
class GroundedAnswer:
    text: str
    excerpts: list[RetrievedChunk]


class AnswerProvider(ABC):
    @abstractmethod
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> GroundedAnswer: ...


_REQUEST_START = re.compile(
    r"^\s*(?:how|what|when|where|which|why|can|could|do|does|is|are|will|should|please)\b"
)
_CONTEXT_WORDS = {
    "about", "after", "again", "also", "before", "could", "from", "have", "into",
    "just", "more", "must", "only", "some", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "want", "were", "what", "when",
    "where", "which", "will", "with", "would", "your",
}


def _content_words(text: str) -> set[str]:
    return {
        word for word in re.findall(r"\b[a-z]{4,}\b", text.casefold())
        if word not in _CONTEXT_WORDS
    }


class ContextAnswerProvider(AnswerProvider):
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> GroundedAnswer:
        if not chunks:
            return GroundedAnswer("I don't have enough information in the knowledge base to answer that.", [])

        # Extractive answers quote the best-matching excerpt per requested part.
        # Prefer explicit question sentences over background when both appear.
        sentences = re.findall(r"[^.!?]+[.!?]?", question.casefold())
        requests = [s for s in sentences if s.endswith("?") or _REQUEST_START.match(s)]
        clauses = (part for sentence in requests or sentences for part in re.split(r"\band\b", sentence))
        words_by_chunk = [_content_words(chunk.text) for chunk in chunks]
        words_by_title = [_content_words(chunk.title) for chunk in chunks]
        selected: dict[str, RetrievedChunk] = {}
        for clause in clauses:
            words = _content_words(clause)
            # Break text-overlap ties by topic, then by retrieval order.
            best = max(
                range(len(chunks)),
                key=lambda i: (len(words & words_by_chunk[i]), len(words & words_by_title[i])),
            )
            if words & words_by_chunk[best]:
                selected[chunks[best].chunk_id] = chunks[best]

        excerpts = list(selected.values()) or chunks[:1]
        text = " ".join(chunk.text for chunk in excerpts)
        return GroundedAnswer(f"Based on the support knowledge base: {text}", excerpts)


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

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> GroundedAnswer:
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
                        "Say when context is insufficient. After each factual claim, "
                        "cite only the excerpts that support it using their numbered markers "
                        "(e.g. [1][3]). Do not cite merely related excerpts."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        text = response.choices[0].message.content or ""
        markers = re.findall(r"\[([0-9]{1,6})\]", text)
        indexes = dict.fromkeys(int(marker) - 1 for marker in markers)
        excerpts = [chunks[i] for i in indexes if 0 <= i < len(chunks)]
        text = re.sub(r"[ \t]*\[[0-9]{1,6}\]", "", text).strip()
        return GroundedAnswer(text, excerpts)
