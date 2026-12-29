import re
from transformers import pipeline
from recommender import TOPICS


MODEL_NAME = (
    "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
)

INTENT_LABELS = {
    "anxiety": "anxiety, excessive worry or nervousness",
    "stress": "stress management and coping with pressure",
    "sleep": "sleep problems or improving sleep",
    "depression": "low mood, sadness or depression",
    "meditation": "meditation, mindfulness or relaxation",
    "mood tracking": "tracking moods and emotions",
    "journaling": "writing thoughts in a personal journal",
    "habits": "building habits and daily routines",
    "cbt": "cognitive behavioral therapy exercises",
    "greeting": "greeting or casual small talk",
    "follow_up": "asking about a previously recommended app",
    "app_lookup": "asking about a specific named app",
    "unrelated": "a topic unrelated to mental health or apps"
}


GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hello there",
    "hey there",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you"
}


FOLLOW_UP_PATTERNS = [
    r"(?:please )?tell me more",
    r"tell me more about (?:the )?(?:first|second|third)(?: app| option| recommendation)?",
    r"tell me about (?:the )?(?:first|second|third)(?: app| option| recommendation)?",
    r"what about (?:the )?(?:first|second|third)(?: app| option| recommendation)?",
    r"(?:the )?(?:first|second|third)(?: app| option| recommendation)",
    r"(?:app|option|recommendation) [123]",
    r"tell me more about (?:app|option) [123]",
    r"is it free",
    r"how much does it cost",
    r"what are its features",
    r"how does it work",

    r"(?:(?:can|could|would) you )?"
    r"(?:explain|describe|elaborate on|"
    r"give me more information about) "
    r"(?:the )?(?:first|second|third)"
    r"(?: app| option| recommendation)(?: please)?",
]

TOPIC_ALIASES = {
    "anxiety": [
        "anxious", "nervous", "nervousness",
        "worried", "worrying"
    ],
    "stress": [
        "stressed", "stressful"
    ],
    "sleep": [
        "sleeping", "insomnia", "bedtime",
        "fall asleep", "falling asleep", "lying awake"
    ],
    "depression": [
        "depressed", "low mood"
    ],
    "meditation": [
        "meditate", "mindfulness", "guided meditation"
    ],
    "mood tracking": [
        "mood tracker", "track my mood",
        "track my emotions", "record my feelings"
    ],
    "journaling": [
        "journal", "diary", "write down my thoughts"
    ],
    "habits": [
        "habit", "daily routine", "daily routines"
    ],
    "cbt": [
        "cognitive behavioral therapy"
    ]
}
GREETING_PATTERNS = [
    r"(?:hi|hello|hey)(?: there)?"
    r"(?: how (?:are you|are things|is it going))?",

    r"good (?:morning|afternoon|evening)"
    r"(?: to you(?: too)?)?",

    r"(?:nice|pleased|great) to meet you(?: too)?",

    r"how (?:are things|is it going)"
]


FOLLOW_UP_PATTERNS += [
    r"(?:what|which) features "
    r"(?:does|do) "
    r"(?:it|that one|this one|that app|this app|the app) "
    r"(?:offer|have|include)",

    r"is there (?:a |an )?"
    r"(?:subscription(?: fee)?|monthly fee|annual fee|cost|charge) "
    r"(?:for|to use) "
    r"(?:it|that one|this one|that app|this app|the app)",

    r"does (?:it|that one|this one|that app|this app) "
    r"(?:cost money|require a subscription)",

    r"(?:what is|whats) the "
    r"(?:price|cost|subscription fee) of "
    r"(?:it|that one|this one|that app|this app)"
]


TOPIC_PATTERNS = {
    "anxiety": [
        r"\bworr(?:y|ies|ied|ying)\b",
        r"\bnervous(?:ness)?\b",
        r"\banxious(?:ness)?\b"
    ],

    "stress": [
        r"\bburn(?:ed|t) out\b",
        r"\bburnout\b",
        r"\bdecompress(?:ing)?\b",
        r"\boverwhelm(?:ed|ing)?\b",
        r"\bcoping with pressure\b"
    ],

    "sleep": [
        r"\bwak(?:e|ing) up\b.{0,40}"
        r"\b(?:night|nighttime|midnight|bedtime)\b",

        r"\btrouble (?:falling|staying) asleep\b",
        r"\b(?:poor|restless|interrupted) sleep\b"
    ],

    "depression": [
        r"\bpersistent sadness\b",
        r"\bfeeling down\b",
        r"\bloss of motivation\b"
    ],

    "meditation": [
        r"\bmindful(?:ness)?\b",
        r"\bbreathing exercises\b",
        r"\bmeditat(?:e|ion|ing)\b"
    ],

    "mood tracking": [
        r"\bmood trackers?\b",

        r"\b(?:track(?:s|ing)?|"
        r"record(?:s|ing)?|"
        r"log(?:s|ging)?|"
        r"monitor(?:s|ing)?|"
        r"keep(?:s|ing)? (?:a )?record of) "
        r"(?:(?:my|daily|personal|the) ){0,3}"
        r"(?:moods?|emotions?|feelings?)\b"
    ],

    "journaling": [
        r"\bjournals?\b",
        r"\bjournaling\b",
        r"\bdiar(?:y|ies)\b",
        r"\bpersonal reflections?\b",
        r"\breflective writing\b",

        r"\b(?:write|writing|document|documenting|"
        r"record|recording|capture|capturing) "
        r"(?:down )?"
        r"(?:(?:my|personal|daily) ){0,2}"
        r"(?:thoughts|reflections)\b"
    ],

    "habits": [
        r"\bhabits?\b",
        r"\broutines?\b",
        r"\b(?:daily|personal|long term) goals?\b",
        r"\bgoals? (?:i|we) set\b",
        r"\bgoal setting\b"
    ],

    "cbt": [
        r"\bcognitive restructuring\b",
        r"\bcognitive behavio(?:u)?ral therapy\b",
        r"\bthought challenging\b"
    ]
}
class IntentClassifier:

    def __init__(self):
        print("Loading intent classification model...")

        self.classifier = pipeline(
            task="zero-shot-classification",
            model=MODEL_NAME,
            device=-1
        )

        self.label_to_intent = {
            label: intent
            for intent, label in INTENT_LABELS.items()
        }

        print("Intent classification model ready.")

    def normalize_text(self, text):
        text = text.casefold()
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(text.split())

    def get_mentioned_topics(self, text):
        normalized = self.normalize_text(text)

        mentioned_topics = []

        for topic in TOPICS:

            terms = [topic] + TOPIC_ALIASES.get(topic, [])

            alias_match = any(
                re.search(
                    rf"\b{re.escape(term)}\b",
                    normalized
                )
                for term in terms
            )

            pattern_match = any(
                re.search(pattern, normalized)
                for pattern in TOPIC_PATTERNS.get(topic, [])
            )

            if alias_match or pattern_match:
                mentioned_topics.append(topic)

        return mentioned_topics

    def check_rules(self, text):
        normalized = self.normalize_text(text)

        # Layer 1: Recognize complete greetings
        if normalized in GREETINGS:
            return "greeting"

        for pattern in GREETING_PATTERNS:
            if re.fullmatch(pattern, normalized):
                return "greeting"

        # Remove introductory greetings from longer requests
        normalized = re.sub(
            r"^(?:hello there|hey there|hi there|"
            r"good morning|good afternoon|"
            r"good evening|hi|hello|hey)\s+",
            "",
            normalized,
            count=1
        )

        # Layer 2: Recognize conversational follow-ups
        for pattern in FOLLOW_UP_PATTERNS:
            if re.fullmatch(pattern, normalized):
                return "follow_up"

        # Recognize exact topic names
        if normalized in TOPICS:
            return normalized

        # Layer 3: Detect topics using aliases and patterns
        mentioned_topics = self.get_mentioned_topics(normalized)

        # Layer 4: Recognize negated requests
        negative_request = re.search(
            r"\b(?:do not|don t|dont|would not|wouldn t|"
            r"never) (?:want|need|recommend|prefer)\b"
            r"|\bnot (?:interested in|looking for|for)\b",
            normalized
        )

        if negative_request and mentioned_topics:
            return "uncertain"

        # Layer 5: Identify personal context and requests
        personal_request = re.search(
            r"\bi (?:feel|am|m|have|need|want|"
            r"would like|struggle|experience|keep|"
            r"cannot|can t|ve been|wish|"
            r"hope|try|forget)\b"

            r"|\bmy (?:mind|thoughts|moods?|"
            r"emotions?|feelings|sleep|worries|"
            r"habits|routines)\b"

            r"|\b(?:can|could|would) you "
            r"(?:recommend|suggest|help me find)\b"

            r"|\b(?:do you have|are there|"
            r"help me find|recommend something|"
            r"suggest something)\b"

            r"|\bplease (?:recommend|suggest|help)\b",

            normalized
        )

        if personal_request and mentioned_topics:

            # Ask for clarification when multiple
            # categories are detected
            if len(mentioned_topics) > 1:
                return "uncertain"

            return mentioned_topics[0]

        # Layer 6: Recognize unspecified requests
        if not mentioned_topics:

            unspecified_request = re.search(
                r"\b(?:no idea|not sure|unsure|"
                r"do not know|don t know) "
                r"(?:what|which)\b",
                normalized
            )

            if unspecified_request:
                return "uncertain"

            general_request = re.fullmatch(
                r"(?:(?:can|could|would) you )?"
                r"(?:please )?help me "
                r"(?:find|choose|pick) "
                r"(?:something|an app|some apps)"
                r"(?: useful| helpful| suitable)?"
                r"(?: please)?",
                normalized
            )

            if general_request:
                return "uncertain"

        # Layer 7: Use transformer for remaining messages
        return None

    def classify(self, text):
        text = text.strip()

        if not text:
            return {
                "intent": "uncertain",
                "score": None,
                "method": "validation",
                "predictions": []
            }

        # Step 1: Check conversational rules
        rule_result = self.check_rules(text)

        if rule_result:
            return {
                "intent": rule_result,
                "score": None,
                "method": "rule-based",
                "predictions": []
            }

        # Step 2: Use transformer classification
        result = self.classifier(
            text,
            candidate_labels=list(INTENT_LABELS.values()),
            hypothesis_template="This message is about {}.",
            multi_label=False
        )

        predictions = []

        for label, score in zip(
            result["labels"],
            result["scores"]
        ):
            predictions.append({
                "intent": self.label_to_intent[label],
                "score": float(score)
            })

        best = predictions[0]
        second = predictions[1]

        margin = best["score"] - second["score"]

        # Step 3: Handle uncertainty
        if best["score"] < 0.40 or margin < 0.10:
            intent = "uncertain"
        else:
            intent = best["intent"]

        return {
            "intent": intent,
            "score": best["score"],
            "method": "transformer",
            "predictions": predictions
        }


if __name__ == "__main__":
    classifier = IntentClassifier()

    while True:
        message = input(
            "\nEnter a message (or 'exit'): "
        ).strip()

        if message.lower() == "exit":
            break

        result = classifier.classify(message)

        print("\nDetected intent:", result["intent"])
        print("Classification method:", result["method"])

        if result["score"] is not None:
            print(f"Model score: {result['score']:.4f}")

        if result["predictions"]:
            print("\nTop 3 predictions:")

            for prediction in result["predictions"][:3]:
                print(
                    f"{prediction['intent']}: "
                    f"{prediction['score']:.4f}"
                )