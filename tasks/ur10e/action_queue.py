"""Train stage-1 action expert on card 7 only after LoRA completes successfully."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from tasks.ur10e.queue import idle_cards, read


def publish(path, **values):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'pid': os.getpid(), 'updated_at': time.time(), **values}, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after', type=Path, required=True, help='Existing LoRA/full queue output')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--card', type=int, default=7)
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    status = args.output / 'queue.json'
    if args.status:
        print(json.dumps(read(status, {'state': 'not_started'}), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / 'queue.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = read(status, {})
    pid = old.get('child_pid')
    if pid and Path(f'/proc/{pid}/cmdline').exists() and b'tasks.ur10e.train' in Path(f'/proc/{pid}/cmdline').read_bytes():
        raise RuntimeError(f'Training child {pid} still active')
    previous_free = False
    while True:
        parent = read(args.after / 'queue.json', {}).get('jobs', {}).get('lora', {})
        if parent.get('state') in ('failed', 'stalled'):
            publish(status, state='blocked', reason='LoRA did not finish successfully')
            return
        checkpoint = read(args.after / 'lora/latest.json', {})
        complete = read(Path(checkpoint.get('path', '/nonexistent')) / 'complete.json', {})
        if parent.get('state') != 'complete' or complete.get('step') != 6250:
            publish(status, state='waiting_for_lora', card=args.card, after=str(args.after))
            time.sleep(30)
            continue
        try:
            free = args.card in idle_cards()
        except (subprocess.SubprocessError, OSError):
            free = False
        if not (free and previous_free):
            previous_free = free
            publish(status, state='waiting_for_idle_card', card=args.card)
            time.sleep(30)
            continue
        latest = read(args.output / 'latest.json', {}).get('step', 0)
        targets = [step for step in (2, 100, 2600) if step > latest]
        if not targets:
            publish(status, state='complete', step=latest, card=args.card)
            return
        target = targets[0]
        if target == 2600 and read(args.output / 'preflight.json', {}).get('state') != 'passed':
            publish(status, state='failed', reason='Missing 100-step preflight')
            return
        log = args.output / f'train-to-{target}-{int(time.time())}.log'
        command = [sys.executable, '-u', '-m', 'tasks.ur10e.train', '--mode', 'action',
                   '--config', 'configs/vla/ur10e/action_stage1.yaml', '--output', str(args.output),
                   '--stop-after', str(target), '--workers', '0']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.card), OMP_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
        started = time.time()
        with log.open('w') as stream:
            child = subprocess.Popen(command, cwd=os.environ['LINGBOT_CODE'], env=env,
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            stopped = None
            while child.poll() is None:
                progress = args.output / 'status.json'
                heartbeat = max(started, progress.stat().st_mtime if progress.exists() else 0)
                if stopped is None and time.time() - heartbeat > 1800:
                    os.killpg(child.pid, signal.SIGTERM)
                    stopped = time.time()
                elif stopped is not None and time.time() - stopped > 30:
                    os.killpg(child.pid, signal.SIGKILL)
                publish(status, state='stalled' if stopped else 'running', child_pid=child.pid,
                        card=args.card, target=target, resumed_from=latest, log=str(log))
                time.sleep(30)
        if child.returncode or read(args.output / 'latest.json', {}).get('step') != target:
            publish(status, state='failed', exit_code=child.returncode, log=str(log), target=target)
            return
        previous_free = False


if __name__ == '__main__':
    main()
