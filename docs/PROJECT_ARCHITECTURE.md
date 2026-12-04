# TRACE-X Project Architecture

## 1. Overview
TRACE-X is a synthetic-data-based digital forensics investigation prototype.

## 2. Technology Stack
- Python
- Flask
- Scikit-learn
- HTML, CSS and JavaScript
- SQLite

## 3. Main Components

### Data Layer
Stores synthetic case information and investigation records.

### Machine Learning Layer
Processes messages and predicts their categories.

### Analysis Layer
Provides message pattern analysis, contact relationships,
location analysis and statement verification.

### Web Application Layer
Uses Flask APIs to connect the backend with the dashboard.

### Frontend Layer
Provides case summaries, messages, maps, network graphs,
message classification and statement verification interfaces.

## 4. Limitations
The current prototype uses synthetic data.
Predictions are investigative leads and require human review.
Real-world deployment requires further validation and testing.
