import sqlite3
import re
from pathlib import Path
from contextlib import closing

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DB_PATH = Path(__file__).resolve().parent / "mental_health.db"


# Expand supported topics into relevant search terms
TOPICS = {
    "anxiety": "anxiety anxious worry panic",
    "stress": "stress coping relaxation stress management",
    "sleep": "sleep insomnia bedtime sleep tracking",
    "depression": "depression low mood emotional wellbeing",
    "meditation": "meditation mindfulness breathing exercises",
    "mood tracking": "mood tracker mood tracking emotional log",
    "journaling": "journal journaling diary reflection",
    "habits": "habit tracking habits routines goals",
    "cbt": "cognitive behavioral therapy cbt exercises"
}


class AppRecommender:

    def __init__(self, db_path=DB_PATH):
        self.apps = self.load_apps(db_path)

        if not self.apps:
            raise RuntimeError("No applications found in database.")

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        documents = [
            app["search_text"] for app in self.apps
        ]

        self.tfidf_matrix = (
            self.vectorizer.fit_transform(documents)
        )

        print(f"Loaded {len(self.apps)} distinct app names.")

    def load_apps(self, db_path):
        # Open database in read-only mode
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"

        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT
                    app_name,
                    description,
                    conditions,
                    features,
                    price,
                    source_file
                FROM app_records
                ORDER BY id
            """).fetchall()

        grouped = {}

        for row in rows:
            name = row["app_name"].strip()
            if row["source_file"] == "mental_health_apps_psyberguide.sql":
                name = re.sub(r"\s+Review$", "", name, flags=re.IGNORECASE)
            key = " ".join(name.casefold().split())

            if not key:
                continue

            if key not in grouped:
                grouped[key] = {
                    "name": name,
                    "descriptions": set(),
                    "conditions": set(),
                    "features": set(),
                    "prices": set(),
                    "sources": set()
                }

            app = grouped[key]

            for field, target in [
                ("description", "descriptions"),
                ("conditions", "conditions"),
                ("features", "features"),
                ("price", "prices"),
                ("source_file", "sources")
            ]:
                if row[field]:
                    app[target].add(row[field].strip())

        apps = []

        for app in grouped.values():
            search_text = " ".join(
                [app["name"]]
                + sorted(app["descriptions"])
                + sorted(app["conditions"])
                + sorted(app["features"])
            )

            apps.append({
                "name": app["name"],
                "search_text": search_text,
                "descriptions": sorted(app["descriptions"]),
                "prices": sorted(app["prices"]),
                "sources": sorted(app["sources"])
            })

        return apps

    def recommend(self, topic, top_k=3, min_score=0.06):
        topic = topic.strip().lower()

        # Do not recommend apps for unsupported topics
        if topic not in TOPICS:
            return []

        search_query = TOPICS[topic]

        query_vector = self.vectorizer.transform(
            [search_query]
        )

        similarity_scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        ranked_indices = similarity_scores.argsort()[::-1]

        recommendations = []

        for index in ranked_indices:
            score = float(similarity_scores[index])

            if score < min_score:
                break

            app = self.apps[index]

            recommendations.append({
                "name": app["name"],
                "score": round(score, 4),
                "descriptions": app["descriptions"],
                "prices": app["prices"],
                "sources": app["sources"]
            })

            if len(recommendations) >= top_k:
                break

        return recommendations


# Test the recommendation engine independently
if __name__ == "__main__":
    recommender = AppRecommender()

    print("\nSupported topics:")
    print(", ".join(TOPICS.keys()))

    while True:
        topic = input("\nEnter a topic (or 'exit'): ").strip()

        if topic.lower() == "exit":
            break

        if topic.lower() not in TOPICS:
            print("Unsupported topic.")
            continue

        results = recommender.recommend(topic)

        if not results:
            print("No sufficiently relevant applications found.")
            continue

        print("\nMatching applications:")

        for index, app in enumerate(results, start=1):
            print(f"\n{index}. {app['name']}")
            print(f"Similarity score: {app['score']}")
            print(f"Sources: {', '.join(app['sources'])}")