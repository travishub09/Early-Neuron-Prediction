"""CPU-only offline grading. Keep test answers away from the model worker."""
import argparse
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


def boxed(text):
    # Return the final complete box only. Do not recover an earlier answer from truncated output.
    starts = list(re.finditer(r'\\boxed\s*\{', text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for pos in range(start, len(text)):
        if text[pos-1] == '\\':
            continue
        depth += int(text[pos] == '{') - int(text[pos] == '}')
        if depth == 0:
            return text[start:pos].strip() or None
    return None


@lru_cache(maxsize=8192)
def symbolic(expr):
    from math_verify import LatexExtractionConfig, parse
    return parse('$'+expr+'$', extraction_config=[LatexExtractionConfig()],
                 fallback_mode='no_fallback', extraction_mode='first_match')


def grade(task, text, gold):
    text = text.split('\nQuestion:', 1)[0].strip()
    if task == 'svamp':
        tail = text.rsplit('####', 1)[-1].strip() if '####' in text else ''
        match = re.fullmatch(r'([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)\.?', tail)
        pred = match[1].replace(',', '') if match else None
        return pred, 'decimal' if pred else 'unparsed', int(bool(pred) and Decimal(pred)==Decimal(gold))
    if task != 'math500':
        raise ValueError(task)
    pred = boxed(text)
    if not pred:
        return None, 'unparsed', 0
    if pred == gold.strip():
        return pred, 'exact', 1
    from math_verify import verify
    a, b = symbolic(gold), symbolic(pred)
    if not a or not b:
        return pred, 'symbolic_parse_failed', 0
    return pred, 'symbolic', int(verify(a,b,strict=True))


def score(folder, goldpath, manifest, task):
    spec = json.loads(manifest.read_text())['tasks'][task]
    if hashlib.sha256(goldpath.read_bytes()).hexdigest() != spec['gold_sha256']:
        raise ValueError('incorrect gold key')
    answers = json.loads(goldpath.read_text())
    expected = spec['test']['questions']
    if set(answers) != set(expected):
        raise ValueError('incomplete gold key')
    records = {}
    for path in sorted((folder/'scores').glob('batch-*.json')):
        for row in json.loads(path.read_text()):
            i = row['id']
            if i in records or row['document'] != expected[i]:
                raise ValueError('duplicate or mismatched question')
            pred, method, acc = grade(task,row['text'],answers[i])
            records[i] = dict(id=i, document=row['document'], task=task, prediction=pred,
                              method=method, accuracy=acc, kept_sum=row['kept_sum'],
                              scored_executions=row['scored_executions'], stop_reason=row['stop_reason'])
    if records.keys() != expected.keys():
        raise ValueError('incomplete evaluation')
    return [records[i] for i in sorted(records)]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=['svamp','math500'])
    for name in ['folder','goldpath','manifest']:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    rows = score(**vars(args))
    with (args.folder/'graded.jsonl').open('x') as f:
        f.writelines(json.dumps(r)+'\n' for r in rows)
