import re
from dataclasses import dataclass, field

from recommender import AppRecommender, TOPICS
from intent_classifier import IntentClassifier
from sentiment_analyzer import SentimentAnalyzer
from safety_guard import SafetyGuard, CRISIS_RESPONSE

TOPIC_EXPLANATIONS = {
    "anxiety": "Tools focused on worries and nervousness",
    "stress": "Tools focused on managing everyday pressure",
    "sleep": "Tools related to sleep routines and relaxation",
    "depression": "Tools related to low mood",
    "meditation": "Mindfulness and guided meditation tools",
    "mood tracking": "Tools for recording and tracking emotions",
    "journaling": "Tools for writing and reflecting on thoughts",
    "habits": "Tools for organizing goals and daily routines",
    "cbt": "Tools containing cognitive behavioral therapy exercises"
}


@dataclass
class ChatSession:
    recommendations: list = field(default_factory=list)
    selected_index: int | None = None
    safety_hold: bool = False


class MentalHealthChatbot:

    def __init__(self):
        print("Initializing chatbot...\n")

        self.recommender = AppRecommender()
        self.intent_classifier = IntentClassifier()
        self.sentiment_analyzer = SentimentAnalyzer()

        # Reuse the loaded DeBERTa model
        self.safety = SafetyGuard(
            classifier=self.intent_classifier.classifier
        )

        print("\nChatbot ready.")

    def normalize(self, text):
        text = re.sub(r"[^\w\s]", " ", text.casefold())
        return " ".join(text.split())

    def make_result(
        self,
        response,
        route,
        intent=None,
        sentiment=None,
        safety_action=None
    ):
        return {
            "response": response,
            "route": route,
            "intent": intent,
            "sentiment": sentiment,
            "safety_action": safety_action
        }

    def format_recommendations(self, apps):
        lines = []

        for index, app in enumerate(apps, start=1):
            lines.append(f"{index}. {app['name']}")

        return "\n".join(lines)

    def format_app_details(self, app, price_only=False):
        lines = [f"App: {app['name']}"]

        if not price_only:
            descriptions = app.get("descriptions", [])

            if descriptions:
                description = " ".join(
                    descriptions[0].split()
                )

                if len(description) > 400:
                    description = description[:400] + "..."

                lines.append(
                    f"\nHistorical dataset description "
f"(unverified):\n{description}"
f"\n\nThis description may contain promotional claims "
f"that have not been independently verified."
                )

        prices = app.get("prices", [])

        if prices:
            lines.append(
                "\nHistorical pricing information (not verified as current): "
                + "; ".join(prices)
            )
        else:
            lines.append(
                "\nPricing information is unavailable."
            )

        lines.append(
            "\nDataset sources: "
            + ", ".join(app.get("sources", []))
        )

        lines.append(
            "\nPlease verify current features, availability "
            "and prices before using an application."
        )

        return "\n".join(lines)

    def get_option_index(self, text):
        normalized = self.normalize(text)

        positions = {
            "first": 0,
            "second": 1,
            "third": 2
        }

        # Recognize standalone numbers
        standalone_number = re.fullmatch(
            r"[0-9]{1,3}",
            normalized
        )

        if standalone_number:
            return int(standalone_number.group()) - 1

        # Recognize standalone ordinal selections
        standalone_ordinal = re.fullmatch(
            r"(?:the )?(first|second|third)"
            r"(?: app| option| recommendation| one)?",
            normalized
        )

        if standalone_ordinal:
            return positions[standalone_ordinal.group(1)]

        # Recognize references within questions
        ordinal = re.search(
            r"\b(first|second|third)"
            r"(?: app| option| recommendation| one)\b",
            normalized
        )

        if ordinal:
            return positions[ordinal.group(1)]

        # Recognize phrases such as "tell me about the second"
        trailing_ordinal = re.search(
            r"\b(?:about|explain|describe|choose|"
            r"select|pick|show me) "
            r"(?:the )?(first|second|third)"
            r"(?: please)?$",
            normalized
        )

        if trailing_ordinal:
            return positions[trailing_ordinal.group(1)]

        # Recognize numbered recommendations
        numbered = re.search(
            r"\b(?:app|option|recommendation) "
            r"(?:number )?([0-9]{1,3})\b",
            normalized
        )

        if numbered:
            return int(numbered.group(1)) - 1

        return None

    def is_price_only(self, text):
        normalized = self.normalize(text)

        price_question = bool(
            re.search(
                r"\b(?:price|pricing|cost|costs|free|"
                r"subscription|subscriptions|pay|paid|"
                r"fee|fees|how much)\b",
                normalized
            )
        )

        details_question = bool(
            re.search(
                r"\b(?:feature|features|description|"
                r"benefits|how does it work)\b",
                normalized
            )
        )

        return price_question and not details_question

    def handle_follow_up(self, text, session):
        apps = session.recommendations

        if not apps:
            return (
                "We don't have an active application list. "
                "Please search for a topic or provide an "
                "application name first."
            )

        # Check whether the user specified an option
        requested_index = self.get_option_index(text)

        if requested_index is not None:
            index = requested_index

        elif session.selected_index is not None:
            index = session.selected_index

        elif len(apps) == 1:
            index = 0

        else:
            index = None

        # Ask the user to select an application
        if index is None:
            return (
                "Which application would you like "
                "more information about?\n\n"
                + self.format_recommendations(apps)
                + "\n\nYou can enter its recommendation number."
            )

        # Prevent invalid recommendation selections
        if index < 0 or index >= len(apps):
            return (
                "That option is not in the current "
                "recommendation list.\n\n"
                + self.format_recommendations(apps)
            )

        # Remember the currently selected application
        session.selected_index = index

        return self.format_app_details(
            apps[index],
            price_only=self.is_price_only(text)
        )
    def extract_app_query(self, text):
        query = self.normalize(text)

        # Remove trailing politeness
        query = re.sub(r"\s+please$", "", query)

        lookup_patterns = [
            r"(?:(?:can|could|would) you )?"
            r"(?:please )?"
            r"(?:tell me (?:more )?about|"
            r"give me (?:some |more )?information (?:about|on)|"
            r"what is|what s|what about|show me|"
            r"describe|explain|what can you tell me about) "
            r"(.+)",

            r"(?:what|which) features does (.+?) "
            r"(?:offer|have|include)",

            r"how much does (.+?) cost",

            r"is (.+?) free",

            r"does (.+?) require a subscription"
        ]

        explicit_lookup = False

        for pattern in lookup_patterns:
            match = re.fullmatch(pattern, query)

            if match:
                query = match.group(1)
                explicit_lookup = True
                break

        # Recognize explicitly named applications
        app_marker = re.match(
            r"^(?:the )?(?:app|application) "
            r"(?:called|named) ",
            query
        )

        if app_marker:
            query = query[app_marker.end():]

        return query, explicit_lookup, bool(app_marker)

    def find_apps(self, text):
        query, _, _ = self.extract_app_query(text)

        def collect_matches(search_query):
            matches = []

            for app in self.recommender.apps:

                full_name = self.normalize(app["name"])

                short_name = re.split(
                    r"[:–—]|\s+-\s+",
                    app["name"],
                    maxsplit=1
                )[0]

                short_name = self.normalize(short_name)

                if search_query in {full_name, short_name}:
                    matches.append(app)

            return matches

        matches = collect_matches(query)

        # Handle optional words such as "app"
        # without changing legitimate application names
        if not matches:

            shortened_query = re.sub(
                r"\s+(?:app|application)$",
                "",
                query
            )

            if shortened_query != query:
                matches = collect_matches(shortened_query)

        return matches

    def respond(self, message, session):

        # 1. Always run safety screening first
        safety_result = self.safety.assess(message)

        action = safety_result["action"]

        if action != "no_flag":

            # Keep recommendations paused when
            # a meaningful safety concern is raised.
            if (
                action == "escalate"
                or safety_result["method"] in {
                    "concern_rule",
                    "transformer"
                }
            ):
                session.safety_hold = True

            session.recommendations = []
            session.selected_index = None

            return self.make_result(
                safety_result["response"],
                route="safety",
                safety_action=action
            )

        # Do not resume recommendations automatically
        # after an earlier safety concern.
        if session.safety_hold:
            return self.make_result(
                "App recommendations remain paused in "
                "this research session because an earlier "
                "message raised a safety concern.\n\n"
                + CRISIS_RESPONSE,
                route="safety_hold",
                safety_action=action
            )

        # 2. Detect intent and sentiment
        try:
            intent_result = self.intent_classifier.classify(
                message
            )

            sentiment_result = self.sentiment_analyzer.analyze(
                message
            )

        except Exception:
            return self.make_result(
                "I couldn't process your request right now.",
                route="model_error",
                safety_action=action
            )

        intent = intent_result["intent"]
        sentiment = sentiment_result["sentiment"]

        # Check for named applications
        named_matches = self.find_apps(message)

        _, explicit_lookup, named_app_request = (
            self.extract_app_query(message)
        )

        # Identify contextual recommendation selections
        option_index = self.get_option_index(message)

        standalone_selection = bool(
            re.fullmatch(
                r"[0-9]{1,3}|"
                r"(?:the )?(?:first|second|third)"
                r"(?: app| option| recommendation| one)?",
                self.normalize(message)
            )
        )

        # Explicit known application requests take priority
        # over ordinary conversational classifications.
        if (
            named_matches
            and explicit_lookup
            and intent != "greeting"
        ):
            intent = "app_lookup"

        elif (
            named_matches
            and intent not in {
                "greeting", "follow_up"
            }
            and intent not in TOPICS
        ):
            intent = "app_lookup"

        elif named_app_request and intent != "greeting":
            intent = "app_lookup"

        # Use conversation state to interpret selections
        elif (
            session.recommendations
            and option_index is not None
            and (
                intent not in TOPICS
                or standalone_selection
            )
            and intent != "greeting"
        ):
            intent = "follow_up"
        # 3. Handle follow-up questions
        if intent == "follow_up":
            response = self.handle_follow_up(
                message, session
            )

        # 4. Handle greetings
        elif intent == "greeting":
            response = (
                "Hello! I can help you explore mental-health "
                "and wellness applications. What kind of "
                "application are you looking for?"
            )

        # 5. Handle named app searches
        elif intent == "app_lookup":

            matches = named_matches

            # Replace the previous application context
            session.recommendations = matches
            session.selected_index = None

            if len(matches) == 1:

                session.selected_index = 0

                response = self.format_app_details(
                    matches[0],
                    price_only=self.is_price_only(message)
                )

            elif len(matches) > 1:

                response = (
                    "I found multiple matching application "
                    "records in the research database:\n\n"
                    + self.format_recommendations(matches)
                    + "\n\nPlease select the record you would "
                    "like to explore."
                )

            else:

                response = (
                    "I couldn't identify a matching application "
                    "in the research database. Please check "
                    "the application name or search by topic."
                )
        # 6. Search the database by detected topic
        elif intent in TOPICS:
            apps = self.recommender.recommend(intent)

            # Save the full recommendation list
            session.recommendations = apps
            session.selected_index = None

            if not apps:
                response = (
                    "I couldn't find sufficiently relevant "
                    "applications in the research database."
                )

            else:
                topic_display = {
                    "depression": "low mood and depression-related features",
                    "cbt": "cognitive behavioral therapy exercises"
                }.get(intent, intent)

                introduction = (
                    "Here are applications from the research "
                    "database related to "
                    f"{topic_display}:"
                )

                if intent == "depression":
                    introduction += (
                        "\n\nThis category is used to search "
                        "the database, not to diagnose "
                        "a mental-health condition."
                    )

                if (
                    sentiment == "negative"
                    and sentiment_result["score"] >= 0.70
                ):
                    introduction = (
                        "I'm sorry things have been difficult. "
                        + introduction
                    )

                response = (
                    introduction
                    + "\n\n"
                    + self.format_recommendations(apps)
                    + "\n\nWould you like more information "
                    "about any of these applications?"
                    + "\n\nThese are research dataset matches, "
                    "not clinical recommendations."
                )

        # 7. Handle unrelated questions
        elif intent == "unrelated":
            response = (
                "My purpose is to help you explore mental-health "
                "and wellness applications. Is there a particular "
                "feature you are looking for?"
            )

        # 8. Handle uncertain predictions
        else:

            mentioned_topics = (
                self.intent_classifier.get_mentioned_topics(
                    message
                )
            )

            normalized = self.normalize(message)

            negative_request = re.search(
                r"\b(?:do not|don t|dont|would not|"
                r"wouldn t|never) "
                r"(?:want|need|recommend|prefer)\b"
                r"|\bnot (?:interested in|looking for|for)\b",
                normalized
            )

            if negative_request and mentioned_topics:

                session.recommendations = []
                session.selected_index = None

                response = (
                    "I understand. What would you like "
                    "to explore instead? You can describe "
                    "a different need or name an application."
                )

            elif len(mentioned_topics) > 1:

                session.recommendations = []
                session.selected_index = None

                descriptions = []

                for topic in mentioned_topics:

                    label = (
                        "CBT" if topic == "cbt"
                        else topic.capitalize()
                    )

                    descriptions.append(
                        f"- {label}: "
                        f"{TOPIC_EXPLANATIONS.get(topic, topic)}"
                    )

                response = (
                    "You mentioned multiple topics. "
                    "Here is how these application "
                    "categories differ:\n\n"
                    + "\n".join(descriptions)
                    + "\n\nWhich would you like to explore first?"
                )

            elif len(mentioned_topics) == 1:

                topic = mentioned_topics[0]

                label = (
                    "CBT" if topic == "cbt"
                    else topic
                )

                response = (
                    f"Are you looking for applications related "
                    f"to {label}, or did you have something "
                    "else in mind?"
                )

            else:

                response = (
                    "I'm not quite sure which type of application "
                    "you are looking for.\n\n"
                    "I can help you explore these topics:\n\n"
                    + "\n".join(
                        f"- {topic.upper() if topic == 'cbt' else topic.capitalize()}"
                        for topic in TOPICS
                    )
                    + "\n\nYou can also ask about "
                    "a specific application."
                )

        return self.make_result(
            response,
            route="conversation",
            intent=intent,
            sentiment=sentiment,
            safety_action=action
        )


if __name__ == "__main__":
    chatbot = MentalHealthChatbot()
    session = ChatSession()

    print("\nMental Health App Finder")
    print("Research prototype — not a clinical service.")
    print("Type 'exit' to quit.\n")

    while True:
        message = input("You: ").strip()

        if message.lower() == "exit":
            print("\nBot: Goodbye! Take care.")
            break

        if not message:
            continue

        result = chatbot.respond(message, session)

        print(f"\nBot: {result['response']}\n")

        # Development diagnostics
        print(f"[Intent: {result['intent']}]")
        print(f"[Sentiment: {result['sentiment']}]")
        print(f"[Safety: {result['safety_action']}]\n")