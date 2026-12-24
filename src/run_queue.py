"""Run a queue of training experiments one after another (skips runs that already finished).

    python src/run_queue.py experiments/phase_a.txt

Each non-empty, non-comment line of the queue file holds the arguments for train.py.
Logs go to runs/<name>/train.log.
"""
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(queue_file):
    lines = [l.strip() for l in Path(queue_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    for line in lines:
        args = shlex.split(line)
        name = args[args.index("--name") + 1]
        run = ROOT / "runs" / name
        if (run / "val_result.json").exists():
            print(f"skip {name} (done)", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=True)
        print(f"START {name}", flush=True)
        with open(run / "train.log", "w") as log:
            rc = subprocess.call([sys.executable, "-u", str(ROOT / "src" / "train.py")] + args,
                                 stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        res = (run / "val_result.json").read_text().replace("\n", " ") if rc == 0 else f"FAILED rc={rc}"
        print(f"END {name} {res[:400]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
