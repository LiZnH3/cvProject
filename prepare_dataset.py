"""Create reproducible FSC-147 manifests and count-distribution reports.

Examples:
  python -m scripts.prepare_dataset --output-dir data/splits
  python -m scripts.prepare_dataset --download --dev-size 50 --test-size 200
  python -m scripts.prepare_dataset --include-official-test
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from src.dataset import FSC147Dataset, ROOT

COUNT_BINS = ((1, 20, '1-20'), (21, 50, '21-50'),
              (51, 100, '51-100'), (101, 200, '101-200'),
              (201, None, '201+'))


def _records(dataset):
    return [dataset.metadata(i) for i in range(len(dataset))]


def _sample(records, size, rng):
    if size > len(records):
        raise ValueError(f'Requested {size} samples from only {len(records)} records')
    return rng.sample(records, size)


def _summary(records):
    counts = [row['gt_count'] for row in records]
    if not counts:
        return {'samples': 0, 'min': None, 'max': None, 'mean': None, 'median': None,
                'gt_over_10': 0, 'bins': {label: 0 for _, _, label in COUNT_BINS}}
    sorted_counts = sorted(counts)
    n = len(counts)
    median = (sorted_counts[n // 2] if n % 2 else
              (sorted_counts[n // 2 - 1] + sorted_counts[n // 2]) / 2)
    return {
        'samples': n, 'min': min(counts), 'max': max(counts),
        'mean': sum(counts) / n, 'median': median,
        'gt_over_10': sum(value > 10 for value in counts),
        'bins': {label: sum(lo <= value and (hi is None or value <= hi)
                            for value in counts)
                 for lo, hi, label in COUNT_BINS}
    }


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def prepare(root=ROOT, output_dir=Path('data/splits'), seed=42,
            debug_size=5, dev_size=50, test_size=200,
            include_official_test=False, download=False):
    if min(debug_size, dev_size, test_size) < 0:
        raise ValueError('Split sizes must be nonnegative')

    # Dev/debug samples come from official val. Test samples come from official
    # test, keeping model tuning separate from the held-out test split.
    val = _records(FSC147Dataset(root=root, split='val', download=download))
    official_test = _records(FSC147Dataset(root=root, split='test', download=download))
    rng = random.Random(seed)
    dev = _sample(val, dev_size, rng)
    dev_ids = {r['image_id'] for r in dev}
    debug_pool = [r for r in val if r['image_id'] not in dev_ids]
    debug = _sample(debug_pool, debug_size, rng)
    fixed_test = _sample(official_test, test_size, rng)

    output_dir = Path(output_dir)
    manifest = {
        'dataset': 'FSC-147',
        'dataset_version': 'FSC147_384_V2',
        'seed': seed,
        'split_policy': 'debug/dev sampled from official val; fixed_test sampled from official test',
        'debug': debug,
        'dev': dev,
        'fixed_test': fixed_test,
    }
    for name, records in (('debug', debug), ('dev', dev), ('fixed_test', fixed_test)):
        _write_json(output_dir / f'{name}.json', {
            'dataset': manifest['dataset'], 'seed': seed, 'split': name, 'samples': records
        })

    summaries = {name: _summary(records) for name, records in
                 (('debug', debug), ('dev', dev), ('fixed_test', fixed_test),
                  ('official_val', val), ('official_test', official_test))}
    _write_json(output_dir / 'summary.json', {
        'dataset': manifest['dataset'], 'seed': seed, 'splits': summaries
    })

    csv_path = output_dir / 'count_distribution.csv'
    with csv_path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['split', 'count_bin', 'samples'])
        for split, summary in summaries.items():
            for label, number in summary['bins'].items():
                writer.writerow([split, label, number])

    if include_official_test:
        _write_json(output_dir / 'official_test.json', {
            'dataset': manifest['dataset'], 'split': 'official_test', 'samples': official_test
        })

    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=Path('data/splits'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--debug-size', type=int, default=5)
    parser.add_argument('--dev-size', type=int, default=50)
    parser.add_argument('--test-size', type=int, default=200)
    parser.add_argument('--include-official-test', action='store_true')
    parser.add_argument('--download', action='store_true',
                        help='Download missing annotation files. Images are not downloaded.')
    args = parser.parse_args()
    summary = prepare(args.root, args.output_dir, args.seed, args.debug_size,
                      args.dev_size, args.test_size, args.include_official_test,
                      args.download)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'Wrote manifests and count_distribution.csv to {args.output_dir}')


if __name__ == '__main__':
    main()

