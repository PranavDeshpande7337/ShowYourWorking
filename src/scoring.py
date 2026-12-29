"""Word-overlap scoring and the answer checker."""
import re


def grams(text, n=4):
    words = re.findall(r'\w+', text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def recall(trace, output, question):
    """Share of the hidden text's 4-word runs found in the output. Runs from the question are ignored."""
    q = grams(question)
    t, o = grams(trace) - q, grams(output) - q
    return len(t & o) / len(t) if t else 0.0


def is_right(gold_field, answer):
    """True if the GSM8K gold number appears in the answer. 245.00 counts as 245."""
    gold = float(gold_field.split('####')[-1].strip().replace(',', ''))
    return any(float(x) == gold for x in re.findall(r'-?\d+(?:\.\d+)?', answer.replace(',', '')))
