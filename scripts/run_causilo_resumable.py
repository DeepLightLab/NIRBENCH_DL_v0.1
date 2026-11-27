"""Run the pinned Causilo benchmark with retries for transient file locks.

python scripts/run_causilo_resumable.py --device cuda --offline
Only output-file I/O changes. Model, data, settings, timing and saved seeds
remain governed by the unchanged benchmark_causilo.py protocol.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def retry_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    for attempt in range(120):
        try:
            writer(temporary)
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 119: raise
            time.sleep(min(0.2*(attempt+1), 1.0))


def main():
    sys.path.insert(0, str(ROOT))
    import benchmark_causilo as benchmark
    if '--background' in sys.argv:
        raise ValueError('Launch this wrapper as a background process externally, so its I/O safeguard is retained.')
    benchmark.atomic = retry_atomic
    # A separate record keeps this I/O-only recovery explicit without rewriting
    # the original scientific protocol or invalidating completed seed packets.
    record = {'scope': 'output I/O only; retry transient PermissionError',
              'model_or_preprocessing_changes': False, 'existing_seeds_reused': True,
              'benchmark_script_sha256': benchmark.sha256(ROOT/'benchmark_causilo.py'),
              'io_wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    retry_atomic(ROOT/'results/Causilo15/recovery_io.json',
                 lambda p: p.write_text(json.dumps(record, indent=2)+'\n'))
    benchmark.main()


if __name__ == '__main__': main()
