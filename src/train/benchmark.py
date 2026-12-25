import argparse
import copy
import os
import platform
import random
import subprocess
import time
from datetime import date
from typing import Any
from multiprocessing import Pool
from pathlib import Path

import torch

from agents import HeuristicAgent, RLAgent
from model.encoding import ACTOR_ENCODING_SIZE
from model.networks import TarneebPolicyNet, TarneebValueNet
from train import ppo, rollout
from train.evaluate import evaluation
from train.pretrain_bidding import DATA_DIR, pick_device
from train.train_ppo import PRETRAINED, retrain_calling_head

# Measures how fast this machine runs the training of train_ppo.py with its default settings.
# Run from src/: python -m train.benchmark
# Writes docs/benchmark_<system>.md, so the numbers of different machines can be compared side by side.
# python -m train.benchmark <name> writes docs/benchmark_<system>_<name>.md instead, to keep earlier results.

ROUNDS = 256                # rounds per batch, as in train_ppo
PARALLEL_ROUNDS = 64        # rounds per process in the parallel rollout test
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"
SYSTEM_NAMES = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}

CORES = os.cpu_count() or 1

_worker_agent: RLAgent          # set in every worker process by _init_worker


def cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            def sysctl(key: str) -> str:
                return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
            name = sysctl("machdep.cpu.brand_string")
            performance, efficiency = sysctl("hw.perflevel0.physicalcpu"), sysctl("hw.perflevel1.physicalcpu")
            return f"{name} ({performance} performance + {efficiency} efficiency cores)" if efficiency else name
        if system == "Windows":
            return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                  capture_output=True, text=True).stdout.strip()
        if system == "Linux":
            with open("/proc/cpuinfo") as cpuinfo:
                for line in cpuinfo:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def load_policy() -> TarneebPolicyNet:
    ckpt = torch.load(PRETRAINED, map_location="cpu")
    policy = TarneebPolicyNet(**ckpt["config"])
    policy.load_state_dict(ckpt["state_dict"])
    return policy


def synchronize(device: str) -> None:
    # GPU work runs asynchronously: wait for it, so the clock measures the real time
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(fn, device: str = "cpu") -> tuple[Any, float]:
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    return result, time.perf_counter() - start


def per_call(fn, repeats: int = 500) -> float:
    for _ in range(50):
        fn()
    return timed(lambda: [fn() for _ in range(repeats)])[1] / repeats


def _init_worker() -> None:
    global _worker_agent
    torch.set_num_threads(1)
    _worker_agent = RLAgent(load_policy())


def _worker_rollout(seed: int) -> None:
    rollout.collect_batch(_worker_agent, random.Random(seed), PARALLEL_ROUNDS, HeuristicAgent(random.Random(seed + 1)))


def parallel_rollout(processes: int) -> float:
    # rounds per second with this many processes playing rounds at the same time
    with Pool(processes, initializer=_init_worker) as pool:
        pool.map(_worker_rollout, range(processes))         # warm-up: every process has loaded and played
        start = time.perf_counter()
        pool.map(_worker_rollout, range(processes, 2 * processes))
        return processes * PARALLEL_ROUNDS / (time.perf_counter() - start)


def update_time(policy: TarneebPolicyNet, critic: TarneebValueNet, batch: rollout.Batch, device: str) -> float:
    policy, critic = copy.deepcopy(policy).to(device), copy.deepcopy(critic).to(device)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=3e-4)
    value_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    ppo.ppo_update(policy, critic, policy_opt, value_opt, batch, epochs=1)     # warm-up
    return timed(lambda: ppo.ppo_update(policy, critic, policy_opt, value_opt, batch), device)[1]


def main(name: str | None = None) -> None:
    torch.manual_seed(0)
    devices = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "MPS (Apple GPU)" if "mps" in devices else "none"
    policy = load_policy()
    agent = RLAgent(policy)
    rng = random.Random(0)
    heuristic = HeuristicAgent(random.Random(1))
    rollout.collect_batch(agent, rng, 8, heuristic)         # warm-up
    print("measuring rollouts ...")

    phases = {"heuristic bidding": heuristic, "own bidding": None}
    rollouts: dict[str, dict[str, float]] = {device: {} for device in devices}
    prepare: dict[str, float] = {}
    batches: dict[str, rollout.Batch] = {}
    critic = TarneebValueNet()
    for phase, bid_agent in phases.items():
        for device in devices:
            device_agent = RLAgent(copy.deepcopy(policy).to(device))
            rollout.collect_batch(device_agent, rng, 8, bid_agent)      # warm-up
            seat_rounds, rollouts[device][phase] = timed(
                lambda: rollout.collect_batch(device_agent, rng, ROUNDS, bid_agent), device)
        batches[phase], prepare[phase] = timed(lambda: rollout.to_tensors(seat_rounds,
                                                                          *ppo.compute_advantages(seat_rounds, critic)))
    print("measuring updates ...")
    updates = {device: {phase: update_time(policy, critic, batches[phase], device) for phase in phases}
               for device in devices}
    lstm = policy.playing_head.lstm
    cell = torch.nn.LSTMCell(lstm.input_size, lstm.hidden_size)     # computes the same step as lstm
    cell_state = (torch.zeros(1, lstm.hidden_size), torch.zeros(1, lstm.hidden_size))
    with torch.no_grad():
        forward = per_call(lambda: policy.playing_logits(torch.zeros(1, 1, ACTOR_ENCODING_SIZE)))
        lstm_step = per_call(lambda: lstm(torch.zeros(1, 1, lstm.input_size)))
        cell_step = per_call(lambda: cell(torch.zeros(1, lstm.input_size), cell_state))
    print("measuring evaluation and head retraining ...")
    train_policy = copy.deepcopy(policy).to(pick_device())      # train_ppo evaluates on the training device
    evaluation(train_policy, num_deals=200)                     # warm-up
    eval_time = timed(lambda: evaluation(train_policy, num_deals=200))[1]
    has_data = any(DATA_DIR.glob("chunk_*.npz"))
    retrain = timed(lambda: retrain_calling_head(copy.deepcopy(policy), 12))[1] if has_data else None
    print("measuring parallel rollouts ...")
    process_counts = sorted({n for n in (1, 2, 4, 8, 16, CORES) if n <= CORES})
    parallel = {n: parallel_rollout(n) for n in process_counts}

    fastest_device = min(devices, key=lambda d: updates[d]["heuristic bidding"])
    best_processes = max(parallel, key=lambda n: parallel[n])
    train_device = pick_device().type
    iteration_now = rollouts[train_device]["heuristic bidding"] + prepare["heuristic bidding"] \
        + updates[train_device]["heuristic bidding"] + eval_time / 10
    iteration_best = ROUNDS / parallel[best_processes] + prepare["heuristic bidding"] \
        + updates[fastest_device]["heuristic bidding"] + eval_time / 10

    def per_hour(seconds: float) -> str:
        return f"{seconds:.1f} s per iteration, {3600 / seconds:,.0f} iterations or {3600 / seconds * ROUNDS:,.0f} rounds per hour"

    lines = [
        f"# Training benchmark: {SYSTEM_NAMES.get(platform.system(), platform.system())}",
        "",
        f"Generated by `python -m train.benchmark` (run from `src/`) on {date.today()}. It times one training",
        "iteration of `train_ppo.py` with its default settings, starting from the pretrained policy. To compare",
        "another machine, run the same command there: it writes its own `docs/benchmark_<system>.md` next to this one.",
        "",
        "## Machine",
        "| | |",
        "|---|---|",
        f"| OS | {platform.platform(terse=True)} |",
        f"| CPU | {cpu_name()} |",
        f"| logical cores | {CORES} |",
        f"| GPU | {gpu} |",
        f"| Python / PyTorch | {platform.python_version()} / {torch.__version__} |",
        f"| PyTorch CPU threads | {torch.get_num_threads()} |",
        "",
        f"## One training iteration ({ROUNDS} rounds, 5 epochs, minibatch 256)",
        "| Step | heuristic bidding | own bidding |",
        "|---|---|---|",
        *(f"| rollout on {d}, one process | "
          + " | ".join(f"{rollouts[d][p]:.2f} s ({1000 * rollouts[d][p] / ROUNDS:.1f} ms per round)" for p in phases)
          + " |" for d in devices),
        "| advantages + tensors | " + " | ".join(f"{prepare[p]:.2f} s" for p in phases) + " |",
        *(f"| ppo_update on {d} | " + " | ".join(f"{updates[d][p]:.2f} s" for p in phases) + " |" for d in devices),
        f"| evaluation, 200 deals (every 10 iterations) | {eval_time:.2f} s | |",
        f"| calling-head retraining at the switch (once, on {pick_device().type}) | "
        + (f"{retrain:.1f} s" if retrain is not None else "no BC data found") + " | |",
        f"| network forward pass, batch size 1, on the CPU | {1e6 * forward:.0f} µs per decision | |",
        f"| of which one LSTM step: nn.LSTM / nn.LSTMCell (same result) | {1e6 * lstm_step:.0f} µs / {1e6 * cell_step:.0f} µs | |",
        "",
        f"## Parallel rollouts (heuristic bidding, {PARALLEL_ROUNDS} rounds per process)",
        "| processes | rounds per second | speed-up |",
        "|---|---|---|",
        *(f"| {n} | {rate:.0f} | {rate / parallel[1]:.1f}x |" for n, rate in parallel.items()),
        "",
        "## Estimate",
        f"- as `train_ppo.py` runs now (one process, rollout and ppo_update on {train_device}): {per_hour(iteration_now)}",
        f"- with {best_processes} rollout processes on the CPU and ppo_update on {fastest_device}: {per_hour(iteration_best)}",
        "  (parallel rollouts are not built into train_ppo.py yet)",
        "",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    suffix = f"_{name}" if name else ""
    path = DOCS_DIR / f"benchmark_{SYSTEM_NAMES.get(platform.system(), platform.system().lower())}{suffix}.md"
    path.write_text(text, encoding="utf-8")
    print(f"written to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", help="added to the name of the result file")
    main(parser.parse_args().name)
