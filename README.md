# Bodybuilding Coach & Hybrid Review Sentiment

Two Python applications: a bodybuilding-coach chatbot and a hybrid Amazon-review sentiment classifier.

## Prompts and code

LLM instructions are separate UTF-8 text assets in `prompts/`. Application logic stays in Python.

| Prompt | Used by |
| --- | --- |
| `bodybuilding_system.txt` | Coach CLI and coach web server |
| `bodybuilding_interface_language.txt` | Web-only fallback instructions for the selected interface language |
| `sentiment_system.txt` | Hybrid sentiment classifier's LLM fallback |
| `sentiment_review.txt` | Dynamic review text and local-classifier hint |

`prompt_loader.py` resolves the assets relative to the application, not the current working directory. Static prompts are loaded verbatim; dynamic templates are rendered with named placeholders. The JSON example in the static sentiment prompt is literal, not a format string. Preserve the named placeholders and include the prompt files when distributing the application. Prompt files preserve the original whitespace (including no trailing newline).

## Run locally

Create a virtual environment and install `requirements.txt`. Add your own API key to the gitignored `.env` file (see `.env.example`). Run `python bodybuilding_assistant.py` for the CLI or `python server.py` for the coach web app, then open http://127.0.0.1:8000. On Windows, `run.bat` starts the coach app using `bodyvenv`.

The sentiment app needs a trained local model; see `train_sentiment.py` and `sentiment_app.py`.

## Offline prompt regression tests

`python -m unittest discover -s tests -v`

The tests verify exact original prompt text, template rendering, and outgoing messages using mocked clients; no key, API requests, model downloads, datasets or trained local model are required. The web and model-path checks run when their application dependencies are installed. Update the snapshot expectations and evaluate behavior when intentionally changing prompts.
