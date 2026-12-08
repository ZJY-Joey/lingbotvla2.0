"""Run LoRA and full jobs on idle PPUs; checkpoint gates survive SSH disconnects."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def idle_cards():
    result = subprocess.run(["/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi"],
                            capture_output=True, text=True, check=True, timeout=20)
    cards, card = [], None
    for line in result.stdout.splitlines():
        match = re.match(r"\|\s+(\d+)\s+PPU-", line)
        if match:
            card = int(match[1])
        memory = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", line)
        if memory and card is not None:
            if int(memory[1]) < 500:
                cards.append(card)
            card = None
    return cards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--lora-cards", type=int, nargs="+", default=[7])
    parser.add_argument("--full-cards", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--stall-seconds", type=int, default=1800)
    parser.add_argument("--full-retain-parameters", action="store_true")
    args = parser.parse_args()
    status_path = args.output / "queue.json"
    if args.status:
        report = read(status_path, {"state": "not_started"})
        for mode in ("lora", "full"):
            job = report.setdefault("jobs", {}).setdefault(mode, {})
            progress_path = args.output / mode / "status.json"
            job["progress"] = read(progress_path)
            if progress_path.exists():
                job["progress_age_seconds"] = round(time.time() - progress_path.stat().st_mtime)
            pid = job.get("pid")
            job["process_alive"] = bool(pid and Path(f"/proc/{pid}").exists())
        print(json.dumps(report, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(status_path, {}).get("jobs", {})
    for job in previous.values():
        pid = job.get("pid")
        if pid and Path(f"/proc/{pid}/cmdline").exists():
            command = Path(f"/proc/{pid}/cmdline").read_bytes()
            if b"tasks.ur10e.train" in command:
                raise RuntimeError(f"Existing training process {pid}; do not start another queue")
    jobs = {mode: {"state": "waiting", "cards": []} for mode in ("lora", "full")}
    processes, handles, reserved = {}, {}, {}
    previous_free = set()
    while True:
        for mode, process in list(processes.items()):
            code = process.poll()
            if code is None:
                job = jobs[mode]
                progress = args.output / mode / "status.json"
                last = max(job["started_at"], progress.stat().st_mtime if progress.exists() else 0)
                if job.get("stop_sent_at") and time.time() - job["stop_sent_at"] > 30:
                    os.killpg(process.pid, signal.SIGKILL)
                elif not job.get("stop_sent_at") and time.time() - last > args.stall_seconds:
                    job.update(state="stalled", reason="No progress or phase heartbeat within timeout",
                               stop_sent_at=time.time())
                    os.killpg(process.pid, signal.SIGTERM)
                continue
            handles.pop(mode).close()
            del processes[mode]
            reserved.pop(mode)
            latest = read(args.output / mode / "latest.json", {}).get("step", 0)
            target = jobs[mode]["target"]
            if code or latest != target:
                jobs[mode].update(state="failed", exit_code=code,
                                  reason=jobs[mode].get("reason", "Check log; no automatic retry after a failed gate"))
            else:
                jobs[mode].update(state="complete" if target == 6250 else "waiting", cards=[], pid=None)
        try:
            free = set(idle_cards())
            stable_free = free & previous_free
            previous_free = free
        except (subprocess.SubprocessError, OSError):
            stable_free, previous_free = set(), set()
        for cards in reserved.values():
            stable_free.difference_update(cards)
        for mode, job in jobs.items():
            if job["state"] != "waiting":
                continue
            execution = read(args.output / "execution.json", {}).get(mode, {})
            job["paused"] = bool(execution.get("paused", False))
            if job["paused"]:
                continue
            output = args.output / mode
            output.mkdir(exist_ok=True)
            latest = read(output / "latest.json", {}).get("step", 0)
            targets = [s for s in (2, 100, 6250) if s > latest]
            if not targets:
                job.update(state="complete")
                continue
            target = targets[0]
            if target == 6250 and read(output / "preflight.json", {}).get("state") != "passed":
                job.update(state="failed", reason="Missing 100-update preflight receipt")
                continue
            needed = 1 if mode == "lora" else 2
            eligible = stable_free & set(args.lora_cards if mode == "lora" else args.full_cards)
            if len(eligible) < needed:
                job.update(needed_cards=needed, resumed_from=latest, target=target)
                continue
            cards = sorted(eligible, reverse=(mode == "lora"))[:needed]
            stable_free.difference_update(cards)
            command = [sys.executable, "-u"]
            if mode == "full":
                command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "--module"]
            else:
                command += ["-m"]
            command += ["tasks.ur10e.train", "--mode", mode, "--output", str(output), "--stop-after", str(target)]
            # OSS cannot host multiprocessing Unix sockets. Keep data loading
            # in process on every stage, including checkpoint resumes.
            command += ["--workers", "0"]
            if mode == "full" and execution.get("retain_parameters", args.full_retain_parameters):
                command += ["--retain-parameters"]
            log = output / f"train-to-{target}-{int(time.time())}.log"
            handles[mode] = log.open("w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, cards)),
                       OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false")
            processes[mode] = subprocess.Popen(command, cwd=os.environ["LINGBOT_CODE"], env=env,
                                               stdin=subprocess.DEVNULL, stdout=handles[mode],
                                               stderr=subprocess.STDOUT, start_new_session=True)
            reserved[mode] = cards
            job.update(state="running", cards=cards, pid=processes[mode].pid,
                       target=target, resumed_from=latest, log=str(log), started_at=time.time())
            print(json.dumps({mode: job}), flush=True)
        done = all(j["state"] in ("complete", "failed") for j in jobs.values())
        report = {"pid": os.getpid(), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "state": "finished" if done else "running", "jobs": jobs,
                  "card_pools": {"lora": args.lora_cards, "full": args.full_cards}}
        temp = status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(status_path)
        if done:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
