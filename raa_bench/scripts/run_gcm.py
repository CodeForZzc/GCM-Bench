#!/usr/bin/env python3
"""Run the archived paper assignments with the released GCM-Bench pipeline."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
BENCH = SCRIPTS.parent
TREATMENTS = {
    'pace': ('prompt_p1', 5),
    'p1_25': ('prompt_p1', 2.5),
    'p1_5': ('prompt_p1', 5),
    'p1_10': ('prompt_p1', 10),
    'p2_5': ('prompt_v2', 5),
    'p3_5': ('prompt_p3', 5),
    'only_audio': ('only_audio', 5),
    'shifted_p1': ('shifted_p1', 5),
}


def launch(script, *args):
    subprocess.run([sys.executable, '-u', str(SCRIPTS / script), *map(str, args)], check=True)


def run_condition(condition, samples, directory):
    directory.mkdir(parents=True, exist_ok=True)
    sample_file = directory / 'samples.json'
    if sample_file.exists() and json.loads(sample_file.read_text(encoding='utf-8')) != samples:
        raise ValueError(f'Use a different output directory for a different selection: {directory}')
    sample_file.write_text(json.dumps(samples, indent=2) + '\n', encoding='utf-8')
    inference = ['--base-dir', BENCH / 'data', '--task', 'raa', '--sample-file', sample_file,
                 '--model', 'qwen3.5-omni-flash-realtime', '--voice', 'Ethan', '--output-dir', directory]
    if condition == 'baseline':
        launch('inference_baseline.py', *inference)
    else:
        mode, seconds = TREATMENTS[condition]
        launch('inference_optimized.py', *inference, '--inject-mode', mode, '--context-seconds', seconds)

    output = directory / 'raa'
    expected = {output / item for item in samples}
    for stage, filename in (('asr.py', 'output.wav'), ('evaluate_raa.py', 'output.json')):
        missing = sorted(str(path) for path in expected if not (path / filename).is_file())
        if missing:
            raise RuntimeError(f'{stage} requires {filename} for {len(missing)} samples; first missing: {missing[0]}')
        launch(stage, '--root-dir', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=('main', 'window', 'prompt', 'component'), default='main')
    parser.add_argument('--sample', help='Run a specific sample ID in the selected panel')
    parser.add_argument('--output-dir', type=Path, default=BENCH / 'out' / 'gcm')
    parser.add_argument('--dry-run', action='store_true', help='Print assignment sizes without calling services')
    args = parser.parse_args()
    if not args.dry_run:
        from dotenv import load_dotenv

        load_dotenv(BENCH / '.env')
        required = ('DASHSCOPE_API_KEY', 'OPENAI_BASE_URL', 'OPENAI_API_KEY', 'ASR_OSS_URI')
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            parser.error(f'Configure these values in raa_bench/.env: {", ".join(missing)}')
        if shutil.which('ossutil') is None:
            parser.error('Install ossutil before running transcription.')

    results = json.loads((BENCH / 'paper_results' / 'gcm.json').read_text(encoding='utf-8'))
    for condition, rows in results[args.panel].items():
        samples = [row['sample_id'] for row in rows]
        if args.sample:
            if args.sample not in samples:
                parser.error(f'Sample {args.sample} is not in {args.panel}/{condition}')
            samples = [args.sample]
        directory = args.output_dir / args.panel / condition
        if args.sample:
            directory /= args.sample
        print(f'{args.panel}/{condition}: {len(samples)} inputs', flush=True)
        if not args.dry_run:
            run_condition(condition, samples, directory)


if __name__ == '__main__':
    main()
