"""Cross-check Task 1 exports against the shared input and cached scores."""
import csv
import math
import numpy as np
from shared_data import PACK, load_shared
from task1 import read, table, Path

base = Path('runs/1008/task2_all')

def records(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def verify():
    threshold = read(base/'dev40/selected.json')['threshold']
    summary = []
    predictions = {}
    for name, samples in load_shared().items():
        folder = base/name
        assert read(PACK/f'{name}.json') == records(PACK/f'{name}.csv')
        template = records(PACK/f'{name}_predictions.csv')
        export = records(folder/f'{name}_predictions.csv')
        fixed = records(folder/'fixed.csv')
        assert len(template) == len(samples) == len(export) == len(fixed)
        errors = []
        for src, sample, out, row in zip(template, samples, export, fixed):
            assert src['id'] == sample['id'] == out['id'] == row['id']
            assert row['sha256'] == sample['sha256'] and row['prompt'] == sample['prompt']
            assert float(row['threshold']) == threshold and int(row['gt']) == sample['gt']
            with np.load(base/'cache'/row['cache']) as data:
                count = int((data['scores'] > threshold).sum())
            assert count == int(out['pred']) == int(row['pred']) == predictions.setdefault(src['id'],count)
            errors.append(count-sample['gt'])
        m = next(r for r in records(folder/'metrics.csv') if float(r['threshold']) == threshold)
        assert math.isclose(float(m['MAE']),sum(map(abs,errors))/len(samples))
        assert math.isclose(float(m['RMSE']),math.sqrt(sum(e*e for e in errors)/len(samples)))
        summary.append(dict(split=name,**m))
    assert len(predictions)==240
    table(base/'summary.csv',summary)
    print('Verified all 240 distinct images and 270 exported rows.')

if __name__ == '__main__':
    verify()
