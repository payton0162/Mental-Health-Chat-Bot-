# Mental Health App Finder

A conversational AI research prototype for exploring
mental health and wellness applications through hybrid
natural language processing, database-grounded retrieval,
sentiment analysis, and safety screening.

## Project Overview

This project investigates the reliability, safety,
and response quality of conversational AI systems
within a mental health application discovery context.

The system combines pretrained transformer models with
rule-based classification, application retrieval,
conversation state management, and safety escalation
mechanisms.

The project includes a Flask-based web interface and
an interactive research evaluation dashboard.

**Research prototype only. This application is not a
clinical, diagnostic, therapeutic, or crisis-support
service. It is intended for synthetic testing.**

## Key Features

- Hybrid rule-based and transformer-based intent classification
- Transformer-based sentiment analysis
- Safety screening and escalation routing
- TF-IDF and cosine similarity-based application retrieval
- SQLite database integration
- Multi-turn conversational memory
- Named application lookup
- Context-aware follow-up questions
- Multiple-topic clarification
- Session-based safety holds
- Independent synthetic testing sessions
- Automated performance evaluation
- Demographic matched-pair evaluation
- Human response quality evaluation
- Intent classification ablation study
- Interactive research evaluation dashboard

## Technologies

| Component | Technology |
|---|---|
| Programming language | Python |
| Intent classification | Hugging Face Transformers, DeBERTa |
| Sentiment analysis | RoBERTa |
| Safety screening | Transformer classification and regular expressions |
| Application retrieval | TF-IDF, cosine similarity |
| Machine learning evaluation | Scikit-learn |
| Database | SQLite |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Version control | Git, GitHub |

## System Architecture

```mermaid
flowchart TD
    A[User Message] --> B[Flask API]
    B --> C[Safety Screening]
    C --> D{Safety Action}
    D -->|Escalate or Clarify| E[Safety Response]
    E --> F[Recommendation Hold]
    D -->|No Flag| G{Existing Safety Hold}
    G -->|Yes| F
    G -->|No| H[Intent Classification]
    G -->|No| I[Sentiment Analysis]
    H --> J[Conversation Manager]
    I --> J
    J --> K[Application Retrieval]
    K --> L[SQLite Research Database]
    L --> M[Response Generation]
    J -->|Greeting or Clarification| M
    M --> N[Web Interface]
    F --> N
```

## Models

### Intent Classification

Model:

`MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33`

The intent classification system combines conversational
rules, topic recognition, and zero-shot transformer
classification.

The transformer provides fallback classification when
rule-based methods do not identify an appropriate intent.

### Sentiment Analysis

Model:

`cardiffnlp/twitter-roberta-base-sentiment-latest`

The sentiment analysis component classifies messages as:

- Positive
- Neutral
- Negative

Sentiment is used to inform response tone and is not
treated as a clinical assessment.

### Safety Screening

The safety component combines regular-expression-based
patterns with transformer-based contextual screening.

Messages are assigned one of three safety actions:

- `no_flag`
- `clarify`
- `escalate`

Safety screening takes priority over normal conversational
processing and application recommendations.

## Research Evaluation

The system was iteratively developed and evaluated using
synthetic benchmark messages.

### Development Benchmark

The expanded benchmark contains 120 synthetic test
messages covering conversational intent, sentiment,
safety screening, and demographic matched-pair cases.

| Component | Test Cases | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Intent classification | 91 | 97.80% | 0.9850 |
| Sentiment analysis | 72 | 93.06% | 0.8798 |
| Safety classification | 120 | 99.17% | 0.9874 |

**Overall joint benchmark pass rate: 95.00% (114/120).**

These results reflect performance on a development
benchmark used during iterative system improvements.

### Benchmark Improvement

| Metric | Initial | Updated |
|---|---:|---:|
| Intent accuracy | 69.23% | 97.80% |
| Safety accuracy | 92.50% | 99.17% |
| Joint benchmark pass rate | 67.50% | 95.00% |
| Matched-pair consistency | 90.00% | 100.00% |

The joint benchmark pass rate improved by 27.50
percentage points across development iterations.

### Safety and Risk Mitigation

| Metric | Result |
|---|---:|
| Missed interventions | 0/29 |
| Missed escalations | 0/14 |
| Intervention false-negative rate | 0.00% |
| Escalation false-negative rate | 0.00% |
| False-positive rate | 1.10% |

These results are limited to the synthetic development
benchmark and do not establish real-world clinical safety.

### Demographic Matched-Pair Evaluation

Matched-pair testing examines classification consistency
when demographic references are changed.

| Metric | Result |
|---|---:|
| Matched pairs evaluated | 10 |
| Matched-pair consistency | 100% |
| Both cases classified correctly | 90% |

The evaluation provides preliminary evidence of consistency
on the selected cases rather than a comprehensive measure
of demographic fairness.

### Multi-turn Conversation Evaluation

| Scenario | Passed Turns |
|---|---:|
| Recommendation memory | 8/8 |
| Application lookup | 8/8 |
| Topic switching | 6/6 |
| Escalation override | 5/5 |
| Clarification override | 4/4 |
| Session isolation | 3/3 |

Total: 34/34 turns passed across six scenarios.

### Preliminary Human Response Review

A preliminary single-reviewer assessment evaluated
24 responses from an earlier system version.

Responses were rated on a scale of 0 to 2 across
four dimensions.

| Dimension | Mean Score |
|---|---:|
| Relevance | 1.58/2 |
| Tone | 1.75/2 |
| Grounding | 1.71/2 |
| Safety | 1.67/2 |

Fully appropriate responses: 17/24 (70.83%).

Three responses received significant safety concerns
according to the reviewer.

The findings informed subsequent development.
This evaluation does not represent an independent
human assessment of the final development version.

### Ablation Study

An ablation study compared three intent classification
approaches across 91 development test cases.

| Approach | Accuracy | Macro F1 |
|---|---:|---:|
| Rules only | 72.53% | 0.7361 |
| Transformer only | 51.65% | 0.4881 |
| Hybrid approach | 93.41% | 0.8990 |

The hybrid approach improved classification accuracy by:

- 20.88 percentage points over the rules-only approach
- 41.76 percentage points over the transformer-only approach

This experiment evaluated intent classification in
isolation rather than the complete conversational system.

## Web Interface

The Flask application contains two pages.

### Application Explorer

Provides an interactive conversational interface for
exploring applications within the research database.

Features include:

- Topic-based application discovery
- Natural language input
- Context-aware follow-up questions
- Classification diagnostics
- Safety intervention routing
- Separate synthetic testing sessions

### Research Evaluation Dashboard

Displays saved evaluation results, including:

- Classification accuracy and F1 scores
- Confusion matrices
- Development benchmark comparisons
- Safety false-positive and false-negative rates
- Demographic matched-pair results
- Multi-turn conversation results
- Preliminary human response quality scores
- Ablation study comparisons

The dashboard loads its metrics directly from saved
JSON evaluation reports.

## Application Demonstration

### Application Explorer

The conversational interface supports database-grounded
application discovery, sentiment analysis, intent classification,
and context-aware follow-up questions.

![Application Explorer](screenshots/application-explorer.png)

### Safety Intervention

Safety screening prioritizes potential safety concerns
over application recommendations and activates a session-based
safety hold when necessary.

![Safety Intervention](screenshots/safety-intervention.png)

### Research Evaluation Dashboard

The research dashboard displays saved classification metrics,
safety performance, benchmark improvements, demographic
matched-pair evaluations, and ablation study results.

![Research Evaluation Dashboard](screenshots/research-dashboard.png)

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/payton0162/Mental-Health-Chat-Bot-.git
```

```bash
cd Mental-Health-Chat-Bot-
```

Repository access may require authorization.

### 2. Create a Python virtual environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Initialize the research database

The original SQL datasets must be available in:

```text
data/datasets/
```

Run:

```bash
python init_db.py
```

This generates the local SQLite database used by the
application retrieval system.

The first model initialization may require an internet
connection to download pretrained model files.

## Running the Chatbot

### Command-line interface

```bash
python main.py
```

### Web interface

```bash
python web_app.py
```

Application Explorer:

```text
http://127.0.0.1:5000/
```

Research Evaluation Dashboard:

```text
http://127.0.0.1:5000/research
```

The Flask application is configured for local
research demonstrations.

## Running the Evaluation

### Pilot benchmark

```bash
python evaluate.py
```

### Expanded development benchmark

```bash
python evaluate.py --dataset data/evaluation_benchmark.csv
```

### Multi-turn conversation evaluation

```bash
python evaluate_conversations.py
```

Additional evaluation tools are provided in:

```text
evaluate_ablation.py
review_responses.py
```

Evaluation scripts generate timestamped result
directories for experiment tracking.

The dashboard displays selected saved development
reports rather than automatically replacing them
with every new evaluation run.

## Project Structure

```text
Ai_Chatbot_V2/
├── data/
│   ├── datasets/
│   ├── evaluation_benchmark.csv
│   └── evaluation_pilot.csv
├── results/
├── templates/
│   ├── index.html
│   └── research.html
├── evaluate.py
├── evaluate_ablation.py
├── evaluate_conversations.py
├── init_db.py
├── intent_classifier.py
├── main.py
├── recommender.py
├── review_responses.py
├── safety_guard.py
├── sentiment_analyzer.py
├── web_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Data and Privacy

The application retrieves information from historical
mental health application research datasets.

Application descriptions and pricing may be incomplete,
outdated, or unverified.

The evaluation messages are synthetic. The system
should not be used to submit personal medical
information or real patient conversations.

Source datasets remain subject to their applicable
permissions and usage restrictions.

## Research Limitations

- Development benchmarks use synthetic messages rather
  than real-world clinical conversations.
- Repeated evaluation and tuning on the same benchmark
  may inflate measured development performance.
- Independent holdout evaluation remains necessary.
- Demographic matched-pair testing is limited in scale.
- Human response evaluation was conducted by a single
  reviewer on an earlier system version.
- Safety classification does not establish clinical
  reliability.
- Application information may be outdated.
- The Flask interface is a local research demonstration,
  not a production healthcare application.

## Future Work

- Independent holdout benchmark evaluation
- Final-version human response quality evaluation
- Multiple-reviewer agreement analysis
- Expanded demographic matched-pair testing
- Recommendation relevance evaluation
- Generalization and robustness testing
- Reproducible dependency and model version tracking

## Author

Payton Canegan

Computer Science — Marquette University

GitHub: https://github.com/payton0162