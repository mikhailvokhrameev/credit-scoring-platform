"""Run an explicitly configured research experiment or fixed candidate."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml
from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

from src.config import ROOT, load_params
from src.models.train import MODEL_REGISTRY, run_training


def _merge(target, updates, path='params'):
    if not isinstance(updates, dict):
        raise ValueError(f'{path} must be a mapping')
    for key, value in updates.items():
        if key not in target:
            raise ValueError(f'Unknown configuration key: {path}.{key}')
        if isinstance(target[key], dict):
            _merge(target[key], value, f'{path}.{key}')
        else:
            target[key] = value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, help='Named YAML configuration')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--artifact-dir', type=Path)
    parser.add_argument('--device', choices=['cpu', 'gpu'])
    parser.add_argument('--trials', type=int)
    parser.add_argument('--timeout', type=int)
    parser.add_argument('--resume-study')
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a mapping')
    allowed = {'name', 'model', 'mode', 'data_version', 'data_dir', 'artifact_dir', 'device',
               'features', 'params', 'fixed_params', 'threshold', 'search_space', 'split_sha256'}
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
    for key in ('name', 'model', 'mode', 'data_version'):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f'{key} must be a non-empty string')
    if config['model'] not in MODEL_REGISTRY:
        raise ValueError('Unknown model')
    if config['mode'] not in ('research', 'candidate'):
        raise ValueError('mode must be research or candidate')
    device = args.device or config.get('device', 'cpu')
    if device not in ('cpu', 'gpu') or (config['model'] == 'logreg' and device != 'cpu'):
        raise ValueError('Unsupported device for model')
    feature_mode = config.get('features', 'full')
    if feature_mode not in ('full', 'base'):
        raise ValueError('features must be full or base')
    params = load_params()
    _merge(params, config.get('params', {}))
    if args.trials is not None:
        params['hpo']['trials'] = args.trials
    if args.timeout is not None:
        params['hpo']['timeout'] = args.timeout
    if params['cv']['n_splits'] < 2 or params['hpo']['n_splits'] < 2:
        raise ValueError('At least two folds are required')
    trials, timeout = params['hpo']['trials'], params['hpo']['timeout']
    if not isinstance(trials, int) or trials < 0 or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError('HPO trials must be non-negative and timeout positive')
    fixed = config.get('fixed_params')
    space = config.get('search_space')
    if fixed is not None and not isinstance(fixed, dict):
        raise ValueError('fixed_params must be a mapping')
    if space is not None and (not isinstance(space, dict) or not space):
        raise ValueError('search_space must be a non-empty mapping')
    reserved = {'device', MODEL_REGISTRY[config['model']].seed_key}
    supplied = set(fixed or {}) | set(space or {})
    if reserved & supplied:
        raise ValueError(f'Set device and seed through configuration: {sorted(reserved & supplied)}')
    if config['model'] == 'logreg' and supplied - {'C', 'penalty'}:
        raise ValueError(f'Unsupported logreg parameters: {sorted(supplied - {"C", "penalty"})}')
    for name, spec in (space or {}).items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise ValueError('Each search parameter requires a named distribution')
        spec = dict(spec)
        kind = spec.pop('type', None)
        try:
            if kind == 'categorical':
                CategoricalDistribution(**spec)
            elif kind == 'int':
                IntDistribution(**spec)
            elif kind == 'float':
                FloatDistribution(**spec)
            else:
                raise ValueError(f'Unsupported distribution {kind!r}')
        except (TypeError, ValueError) as error:
            raise ValueError(f'Invalid search distribution for {name}: {error}') from error
    if trials and (fixed is not None or space is None):
        raise ValueError('HPO requires search_space and cannot use fixed_params')
    if not trials and (fixed is None or space is not None or args.resume_study):
        raise ValueError('Fixed training requires fixed_params and no search_space or resume')
    threshold = config.get('threshold')
    if config['mode'] == 'candidate' and (trials or not isinstance(threshold, (float, int)) or not 0 <= threshold <= 1):
        raise ValueError('Candidate requires fixed_params, zero HPO trials and a fixed threshold in [0, 1]')
    if config['mode'] == 'research' and threshold is not None:
        raise ValueError('A fixed threshold is only accepted for a candidate')
    data_dir = (args.data_dir or Path(config.get('data_dir', ROOT / 'data'))).resolve()
    artifact_dir = (args.artifact_dir or Path(config.get('artifact_dir', ROOT / 'artifacts'))).resolve()
    split_file = data_dir / 'processed' / 'holdout_ids.json'
    split_hash = hashlib.sha256(split_file.read_bytes()).hexdigest()
    if config.get('split_sha256') and config['split_sha256'] != split_hash:
        raise ValueError('Prepared split does not match split_sha256')
    effective = copy.deepcopy(config)
    effective.update(device=device, data_dir=str(data_dir), artifact_dir=str(artifact_dir),
                     params=copy.deepcopy(params), resume_study=args.resume_study, split_sha256=split_hash)
    params['experiment'] = effective
    print('Effective configuration:', json.dumps(effective, indent=2, ensure_ascii=False), flush=True)
    run_training(config['model'], params, data_dir=data_dir, artifact_dir=artifact_dir, trials=trials,
                 device=device, base=feature_mode == 'base', research=config['mode'] == 'research', isolated=True,
                 fixed_params=fixed, fixed_threshold=threshold, search_space=space, resume_study=args.resume_study)


if __name__ == '__main__':
    main()
