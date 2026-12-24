"""Offline comparison on Apple Silicon or between two Windows CLI builds."""
import argparse
from pathlib import Path
import re
import statistics
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
BASE = '5c958da339b18ba8f5006d51438b940b968a41b5'


def paired(commands, measure, runs):
    elapsed = {label: [] for label in commands}
    for run in range(runs + 1):
        for label in list(commands)[::1 if run % 2 == 0 else -1]:
            duration = measure(label, commands[label])
            if run:
                elapsed[label].append(round(duration, 3))
    for label, values in elapsed.items():
        print(f'{label}  {statistics.median(values):.3f} ms median  {values}', flush=True)


def prepare_reference(dst):
    # Read only the pinned, tracked files. Never replace the working tree or
    # build the old application. Only the CLI benchmark loop is transplanted.
    names = subprocess.check_output(
        ['git', 'ls-tree', '--name-only', '-rz', BASE, '--',
         'Package.swift', 'Sources', 'Tests', 'Vendor/CMicroFrontend'], cwd=ROOT)
    for name in names.decode().rstrip('\0').split('\0'):
        path = dst / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(['git', 'show', f'{BASE}:{name}'], cwd=ROOT))
    main = Path('Sources/wakedive-cli/main.swift')
    old = (dst / main).read_text(encoding='utf8')
    current = (ROOT / main).read_text(encoding='utf8')
    start, end = '    case "bench":', '    case "bench-mic":'
    bench = current[current.index(start):current.index(end)]
    bench = bench.replace('MicroWakeWordEngine(manifestURL: modelURL)',
                          'MicroWakeWordEngine(manifestURL: modelURL, dylibURL: nil, numThreads: 1)')
    (dst / main).write_text(old[:old.index(start)] + bench + old[old.index(end):], encoding='utf8')


def mac(folder, runs, seconds):
    prepare_reference(folder)
    subprocess.run(['bash', 'scripts/build_blood.sh'], cwd=ROOT, check=True)
    commands = {}
    for backend, cwd in [('neon-mixednet', folder), ('blood-mixednet', ROOT)]:
        subprocess.run(['swift', 'build', '-c', 'release', '--product', 'wakedive-cli'],
                       cwd=cwd, check=True)
        commands[backend] = [str(cwd / '.build/release/wakedive-cli'), 'bench',
                             '--seconds', str(seconds), '--model', str(ROOT / 'Models/hey_skydive.json')]
    for frames in (1280, 16000):
        for frontend in (False, True):
            def measure(label, cmd):
                args = cmd + ['--chunk-frames', str(frames)]
                if frontend:
                    args.append('--frontend-only')
                log = subprocess.check_output(args, text=True, cwd=ROOT)
                match = re.search(r'\((\d+) inferences\) in ([\d.]+)s .*backend=([^ ]+)', log)
                expected = 'frontend-only' if frontend else label
                if not match or match[3] != expected or int(match[1]) != (0 if frontend else seconds * 100 // 3):
                    raise ValueError(log)
                return float(match[2]) * 1000
            print(f'{frames} frames, {seconds} seconds, frontend only = {frontend}')
            paired(commands, measure, runs)


def windows(folder, runs, paths):
    # Match the Swift bench seed. Timing here includes process launch and file I/O.
    pcm = bytearray()
    state = 0x12345678
    for _ in range(16000):
        state = (1664525 * state + 1013904223) & 0xffffffff
        signed = state if state < 2**31 else state - 2**32
        pcm.extend(struct.pack('<h', signed >> 18))
    audio = folder / 'seeded.pcm'
    audio.write_bytes(pcm * 300)

    def measure(label, path):
        start = time.perf_counter_ns()
        p = subprocess.run([str(path.resolve()), 'score', str(audio)], capture_output=True, text=True)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if p.returncode != 1 or 'inferences=9999 peak=0.0015625 detected=false' not in p.stderr:
            raise ValueError(f'{label} unexpected result {p.returncode} {p.stderr}')
        return elapsed
    paired(dict(zip(('previous', 'candidate'), paths)), measure, runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', nargs=2, type=Path, metavar=('OLD_CLI', 'NEW_CLI'))
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--seconds', type=int, default=3000, help='Mac duration, multiple of 3')
    args = parser.parse_args()
    if args.runs < 1 or not 3 <= args.seconds <= 86400 or args.seconds % 3:
        parser.error('Use a positive run count and a multiple of 3 seconds between 3 and 86400.')
    with tempfile.TemporaryDirectory() as tmp:
        if args.windows:
            windows(Path(tmp), args.runs, args.windows)
        else:
            mac(Path(tmp), args.runs, args.seconds)
