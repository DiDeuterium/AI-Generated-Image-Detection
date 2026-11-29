"""Resume a frozen evaluation that stopped at its label-count check."""
import argparse
from collections import Counter
import importlib.util
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('experiment', type=Path)
parser.add_argument('failed_job', type=int)
args = parser.parse_args()
path = args.experiment.resolve()
sys.path.insert(0, str(path.parent))
spec = importlib.util.spec_from_file_location('retry_experiment', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.Counter = Counter

protocol = module.PROTOCOL
previous = protocol / 'test_evaluation_started.json'
saved = protocol / f'test_evaluation_started_job{args.failed_job}.json'
assert not (protocol / 'test_results.json').exists()
assert not (protocol / 'test_scores.csv').exists()
assert not saved.exists()
assert module.core.read_json(previous)['lock_sha256'] == module.core.digest(protocol / 'lock.json')
previous.rename(saved)
sys.argv = [str(path), 'evaluate']
module.main()
