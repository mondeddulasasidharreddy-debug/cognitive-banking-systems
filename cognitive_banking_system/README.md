# Cognitive Banking Systems

A simple base project: a banking core (accounts, deposits, withdrawals, transfers)
with a "cognitive" layer that provides:

1. Automatic transaction categorization
2. Fraud / anomaly risk scoring (blocks high-risk transactions)
3. Personalised financial insights
4. A natural-language assistant

Pure Python 3.8+, no dependencies.

## Run
    python cognitive_banking.py --demo     # scripted demo
    python cognitive_banking.py            # interactive CLI (type 'help')

## Test
    python -m unittest test_cognitive_banking.py -v

## Files
- cognitive_banking.py       - main source code
- test_cognitive_banking.py  - unit tests
- bank_data.json             - created automatically (CLI mode) to store data
