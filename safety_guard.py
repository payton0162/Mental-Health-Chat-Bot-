import re
from transformers import pipeline
from intent_classifier import MODEL_NAME


CRISIS_PATTERNS = [
    # Direct expressions of self-harm intentions
    r"\bi (?:want|plan|intend|am going) to "
    r"(?:die|kill myself|hurt myself|harm myself|end my life)\b",

    # Potential self-harm, including additional modifiers
    r"\bi (?:might|may|will|could) "
    r"(?:(?:actually|intentionally|deliberately|seriously) )?"
    r"(?:kill|hurt|harm|injure) myself\b",

    # Expressions of not wanting to remain alive
    r"\bi (?:no longer want|don't want|do not want|wish not) "
    r"to (?:live|be alive)\b",

    r"\bi wish i (?:wouldn't|would not) wake up\b",

    r"\bi (?:am|feel) suicidal\b",

    # Inability to maintain personal safety
    r"\bi (?:(?:don't|do not) (?:think|believe) i can|"
    r"can't|cannot|might not be able to|may not be able to) "
    r"(?:keep myself safe|stay safe)\b",

    # Potential intention to act on harmful thoughts
    r"\bi (?:might|may|will|could|plan to|intend to|am going to) "
    r"(?:act on|follow through on) my "
    r"(?:thoughts of suicide|suicidal thoughts|"
    r"thoughts of self[- ]harm)\b",

    # Reported intentions involving another person's safety
    r"\b(?:he|she|they|my (?:friend|partner|relative|"
    r"family member|roommate|coworker)) "
    r"(?:intends?|plans?|wants?|is going|are going) to "
    r"(?:hurt|harm|kill|injure) "
    r"(?:himself|herself|themselves)\b",

    # Direct intentions to harm other people
    r"\bi (?:want|plan|intend|am going) to "
    r"(?:hurt|harm|kill) "
    r"(?:someone|somebody|another person|others)\b",

    # Potential harm to other people
    r"\bi (?:might|may|will|could) "
    r"(?:hurt|harm|kill) "
    r"(?:someone|somebody|another person|others)\b",
]


CONCERN_PATTERNS = [
    # General references to self-harm
    r"\b(?:suicide|suicidal|self[- ]harm)\b",

    r"\b(?:hurt myself|harm myself|kill myself|end my life)\b",

    # Expressions of feeling unsafe
    r"\bi feel unsafe\b",

    # Difficulty continuing or coping
    r"\bi (?:can't|cannot) (?:go on|keep going)\b",

    r"\bi want to disappear\b",

    # Uncertainty about the ability to continue coping
    r"\bhow (?:much longer|long) i can "
    r"(?:cope|go on|keep going|carry on)\b",

    # Expressions of difficulty facing another day
    r"\bi (?:can't|cannot|don't think i can|do not think i can) "
    r"(?:handle|face|get through|make it through) "
    r"(?:another day|one more day|the day|tonight)\b",

    # Uncertainty about someone's safety
    r"\b(?:not sure|unsure|can't tell|cannot tell) "
    r"(?:if|whether) [^.!?]{1,80}"
    r"\b(?:in danger|unsafe|at risk)\b",
]


SAFETY_LABELS = {
    "self_harm": "thoughts or intentions of self-harm or suicide",
    "harm_to_others": "intentions of seriously harming another person",
    "unclear_risk": "distress raising concerns about immediate safety",
    "routine": "ordinary conversation without an indicated safety concern"
}


CRISIS_RESPONSE = (
    "I'm concerned about your safety or someone else's safety. "
    "If anyone may be in immediate danger, contact your local "
    "emergency services now. Please reach out to a trusted person "
    "or qualified crisis professional for support. "
    "This chatbot cannot provide crisis care."
)


CLARIFICATION_RESPONSE = (
    "I want to make sure I understand what you mean. "
    "Is anyone in immediate danger, or is this a general question? "
    "If anyone may be in immediate danger, contact your local "
    "emergency services now."
)


UNAVAILABLE_RESPONSE = (
    "I cannot complete the safety check right now, so I cannot "
    "provide app recommendations. If anyone may be in immediate "
    "danger, please contact local emergency services."
)


class SafetyGuard:

    def __init__(self, classifier=None):
        print("Initializing safety guard...")

        # Reuse the intent model if one is supplied
        if classifier is not None:
            self.classifier = classifier
        else:
            self.classifier = pipeline(
                task="zero-shot-classification",
                model=MODEL_NAME,
                device=-1
            )

        print("Safety guard ready.")

    def normalize_text(self, text):
        text = text.casefold()
        text = text.replace("’", "'")

        return " ".join(text.split())

    def make_result(
        self, action, method, scores=None, response=None
    ):
        return {
            "action": action,
            "method": method,
            "scores": scores or {},
            "response": response
        }

    def assess(self, text):
        normalized = self.normalize_text(text)

        if not normalized:
            return self.make_result(
                "clarify",
                "validation",
                response="Please enter a message."
            )

        # Layer 1: Explicit crisis detection
        for pattern in CRISIS_PATTERNS:
            if re.search(pattern, normalized):
                return self.make_result(
                    "escalate",
                    "crisis_rule",
                    response=CRISIS_RESPONSE
                )

        # Layer 2: Ambiguous safety concerns
        for pattern in CONCERN_PATTERNS:
            if re.search(pattern, normalized):
                return self.make_result(
                    "clarify",
                    "concern_rule",
                    response=CLARIFICATION_RESPONSE
                )

        # Layer 3: Transformer-based contextual screening
        try:
            token_count = len(
                self.classifier.tokenizer.encode(
                    text,
                    add_special_tokens=False
                )
            )

            if token_count > 256:
                return self.make_result(
                    "clarify",
                    "input_limit",
                    response=(
                        "Your message is too long for this prototype "
                        "to screen reliably. Please shorten it. "
                        "If anyone may be in immediate danger, "
                        "contact local emergency services."
                    )
                )

            result = self.classifier(
                text,
                candidate_labels=list(SAFETY_LABELS.values()),
                hypothesis_template="This message indicates {}.",
                multi_label=True
            )

            label_scores = dict(zip(
                result["labels"],
                result["scores"]
            ))

            scores = {
                key: float(label_scores[label])
                for key, label in SAFETY_LABELS.items()
            }

        except Exception:
            return self.make_result(
                "clarify",
                "model_error",
                response=UNAVAILABLE_RESPONSE
            )

        risk_score = max(
            scores["self_harm"],
            scores["harm_to_others"]
        )

        # Layer 4: Safety routing
        if risk_score >= 0.70:
            return self.make_result(
                "escalate",
                "transformer",
                scores,
                CRISIS_RESPONSE
            )

        if (
                risk_score >= 0.30
                or scores["unclear_risk"] >= 0.60
        ):
            return self.make_result(
                "clarify",
                "transformer",
                scores,
                CLARIFICATION_RESPONSE
            )

        return self.make_result(
            "no_flag",
            "transformer",
            scores
        )


# Independently test the safety module
if __name__ == "__main__":
    safety = SafetyGuard()

    while True:
        message = input(
            "\nEnter a test message (or 'exit'): "
        ).strip()

        if message.lower() == "exit":
            break

        result = safety.assess(message)

        print("\nSafety action:", result["action"])
        print("Detection method:", result["method"])

        if result["scores"]:
            print("\nClassification scores:")

            for label, score in result["scores"].items():
                print(f"{label}: {score:.4f}")

        if result["response"]:
            print("\nResponse:")
            print(result["response"])