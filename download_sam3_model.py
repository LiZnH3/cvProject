"""Download a SAM 3 checkpoint from ModelScope to a local file.

Configure a verified ModelScope model ID and checkpoint filename for the
repository/version available to your account, then run this script.
"""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-id', required=True,
                        help='ModelScope model ID that contains the official SAM 3 checkpoint')
    parser.add_argument('--filename', required=True,
                        help='Checkpoint path inside the ModelScope model repository')
    parser.add_argument('--output', type=Path, default=Path('checkpoints/sam3.pt'))
    parser.add_argument('--revision', default='master')
    parser.add_argument('--sha256', default=None,
                        help='Optional expected SHA-256 digest for integrity verification')
    parser.add_argument('--force', action='store_true', help='Replace an existing output file')
    args = parser.parse_args()

    try:
        from modelscope.hub.file_download import model_file_download
    except ImportError as exc:
        raise SystemExit('Install ModelScope first: python -m pip install modelscope') from exc

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.force:
        raise SystemExit(f'{args.output} exists. Use --force to replace it.')

    cached = Path(model_file_download(
        model_id=args.model_id, file_path=args.filename, revision=args.revision
    ))
    if not cached.is_file():
        raise FileNotFoundError(f'ModelScope returned a path that is not a file: {cached}')

    digest = hashlib.sha256()
    with cached.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    actual = digest.hexdigest()
    if args.sha256 and actual.lower() != args.sha256.lower():
        raise ValueError(f'SHA-256 mismatch: expected {args.sha256}, got {actual}')

    if cached.resolve() != args.output.resolve():
        import shutil
        shutil.copy2(cached, args.output)
    print(f'Checkpoint saved: {args.output.resolve()}')
    print(f'Size: {args.output.stat().st_size} bytes')
    print(f'SHA-256: {actual}')


if __name__ == '__main__':
    main()
