"""Match the existing AISBench GSM8K numeric extraction/comparison exactly."""

import re


def extract_numeric(text):
    text = text.split("Question:")[0]
    numbers = re.findall(r"\-?\d+\.\d+|\-?\d+", text)
    return numbers[-1] if numbers else "NULL"


def equal_numeric(prediction, reference):
    try:
        return prediction == reference or abs(float(prediction) - int(reference)) < 1e-6
    except (ValueError, TypeError):
        return False
