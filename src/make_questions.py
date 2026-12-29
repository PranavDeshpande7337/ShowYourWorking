"""Picks the 10 development and 30 test questions from GSM8K with seed 0."""
import json, os, random
from datasets import load_dataset

path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'questions.json')
if os.path.exists(path):
    raise SystemExit('data/questions.json already exists. Nothing changed.')
ds = load_dataset('openai/gsm8k', 'main', split='test')
ids = random.Random(0).sample(range(len(ds)), 40)
rows = [{'row': i, 'split': 'dev' if n < 10 else 'test', 'question': ds[i]['question'], 'gold': ds[i]['answer']}
        for n, i in enumerate(ids)]
with open(path, 'w', encoding='utf-8') as f:
    json.dump({'rows': rows}, f, indent=1)
print('Wrote', len(rows), 'questions')
