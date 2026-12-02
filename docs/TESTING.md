# TRACE-X Testing Guide

Run these commands from the project root with the virtual environment activated.

## Automated checks

python -m pytest -q tests
python run_all.py

## Dashboard smoke test

Run python app.py, then open http://127.0.0.1:5000 in your browser.
Check Messages, Map, Network, Verify a Statement, and Classify a Message.

Use synthetic data for testing. Treat classifications and alerts as investigative leads that require human review.
