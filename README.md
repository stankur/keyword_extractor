# KeyBERT Topic Extraction

Extract keywords from engineering blog post titles to identify popular topics and trends over time.

## Setup

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python extract_keywords.py
```

## Output

- **`keywords_extracted.json`** - Each title with extracted keywords and scores
- **`keyword_summary.json`** - Aggregated keyword counts (overall + by year)

## Deactivate

```bash
deactivate
```

