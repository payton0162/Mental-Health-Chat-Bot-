import json
import secrets

from pathlib import Path

from flask import (
    Flask,
    jsonify,
    request,
    render_template
)

from main import MentalHealthChatbot, ChatSession


app = Flask(__name__)


# PROJECT DIRECTORY

BASE_DIR = Path(__file__).resolve().parent


# SAVED EVALUATION RESULTS

REPORT_FILES = {

    "benchmark": (
        "results/benchmark_20261229_151004/"
        "evaluation_metrics.json"
    ),

    "conversations": (
        "results/conversations_20261229_151227/"
        "conversation_metrics.json"
    ),

    "review": (
        "results/benchmark_20261228_153004/"
        "review_summary_payton.json"
    ),

    "ablation": (
        "results/ablation_evaluation_benchmark_20261229_152420/"
        "ablation_metrics.json"
    )

}


# OPTIONAL INITIAL BENCHMARK FOR COMPARISON

BASELINE_FILE = (
    "results/benchmark_20261227_184853/"
    "evaluation_metrics.json"
)


# INITIALIZE CHATBOT

chatbot = MentalHealthChatbot()


# STORE INDIVIDUAL CONVERSATION SESSIONS

sessions = {}


# LOAD EVALUATION JSON FILES

def load_report(relative_path):

    file_path = BASE_DIR / relative_path

    with file_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    if not isinstance(report, dict):

        raise ValueError(
            "Evaluation report must contain a JSON object."
        )

    return report


# APPLICATION EXPLORER PAGE

@app.get("/")
def index():

    return render_template("index.html")


# RESEARCH EVALUATION DASHBOARD

@app.get("/research")
def research():

    reports = {}

    errors = []

    sources = REPORT_FILES.copy()

    # Load the four required evaluation reports

    for name, relative_path in REPORT_FILES.items():

        try:

            reports[name] = load_report(relative_path)

        except (OSError, ValueError) as error:

            app.logger.warning(
                "Could not load evaluation report %s: %s",
                name,
                error
            )

            errors.append(relative_path)


    # Load the initial development benchmark if available

    baseline = None

    try:

        initial_report = load_report(BASELINE_FILE)

        if "joint_benchmark_pass_rate" in initial_report:

            baseline = initial_report

            sources["initial_benchmark"] = BASELINE_FILE

    except (OSError, ValueError):

        # The initial benchmark is optional.
        # The dashboard can still operate without it.

        pass


    return render_template(

        "research.html",

        reports=reports,

        errors=errors,

        baseline=baseline,

        sources=sources

    ), 503 if errors else 200


# HEALTH CHECK

@app.get("/api/health")
def health():

    return jsonify({

        "status": "ready",

        "research_prototype": True

    })


# CREATE A SEPARATE CONVERSATION SESSION

@app.post("/api/session")
def create_session():

    session_id = secrets.token_urlsafe(32)

    sessions[session_id] = ChatSession()

    return jsonify({

        "session_id": session_id

    })


# CHATBOT API

@app.post("/api/chat")
def chat():

    data = request.get_json(silent=True)


    # Validate the incoming JSON request

    if not isinstance(data, dict):

        return jsonify({

            "error": "Invalid request."

        }), 400


    session_id = data.get("session_id")

    message = data.get("message")


    # Verify that the conversation session exists

    if (

        not isinstance(session_id, str)

        or session_id not in sessions

    ):

        return jsonify({

            "error": "Invalid conversation session."

        }), 400


    # Validate the message

    if (

        not isinstance(message, str)

        or not message.strip()

    ):

        return jsonify({

            "error": "Please enter a message."

        }), 400


    session = sessions[session_id]


    try:

        # Process the message through the existing chatbot

        result = chatbot.respond(

            message.strip(),

            session

        )


        # Return the chatbot response and session safety state

        return jsonify({

            **result,

            "safety_hold": session.safety_hold

        })


    except Exception:

        # Fail closed if chatbot processing fails.
        # Do not continue providing recommendations.

        session.recommendations = []

        session.selected_index = None

        session.safety_hold = True

        app.logger.exception(
            "Chat processing failed"
        )

        return jsonify({

            "error": (

                "The research prototype could not process "

                "this request. Recommendations have been paused. "

                "If anyone may be in immediate danger, "

                "contact local emergency services."

            ),

            "safety_hold": True

        }), 503


# PREVENT CACHING

@app.after_request
def prevent_caching(response):

    response.headers["Cache-Control"] = "no-store"

    return response


# START LOCAL FLASK SERVER

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5050,

        debug=False,

        threaded=False

    )