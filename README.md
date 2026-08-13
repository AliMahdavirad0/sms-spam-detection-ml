# SMS Spam Detection ML

Classifies SMS messages as `SPAM` or `HAM` using TF-IDF features and classic ML models.

## Features

- Downloads the UCI SMS Spam Collection on first run.
- Trains Multinomial Naive Bayes and Logistic Regression.
- Reports precision, recall, F1-score, and confusion matrices.
- Supports single-message and interactive prediction from the CLI.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py --quick
python main.py -p "Congratulations! You've won a free prize. Call now!"
python main.py --interactive
```

## Output

Dataset:

```text
Messages: 5,572
HAM: 4,825
SPAM: 747
Spam ratio: 13.41%
```

Model comparison:

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.9776 | 0.9844 | 0.8456 | 0.9097 |
| Logistic Regression | 0.9543 | 0.9804 | 0.6711 | 0.7968 |

Example predictions:

```text
[HAM ] Hey, are we still meeting for lunch at 1?
[SPAM] CONGRATULATIONS! You've won a $1000 Walmart gift card! Call now!
[HAM ] Don't forget to pick up milk on your way home.
[SPAM] URGENT: Your account has been compromised. Click here to verify.
```

## Files

- `main.py`: CLI entry point
- `spam_detector.py`: training and prediction pipeline
- `utils.py`: dataset, preprocessing, and plotting helpers

## Dataset

Uses the public [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

## License

MIT
