"""Сборка 4-панельных mean±std-графиков для лабиринта из Comet (проект diploma-maze-v3).

Запуск:
    COMET_API_KEY=...  python make_maze_4panel_mean_std.py

По умолчанию собирает фигуры для трёх уровней сложности (easy/medium/hard) и
двух режимов (train/eval), сохраняя их рядом с этим скриптом под именами
``maze_{level}_v3_{phase}_4panel_mean_std.svg``. Каждая фигура имеет 2×2 сетку:

    ┌──────────────────────┬──────────────────────┐
    │ DQN vs GammaDQN      │ DDQN vs GammaDDQN    │
    ├──────────────────────┼──────────────────────┤
    │ (зарезервировано)    │ (зарезервировано)    │
    └──────────────────────┴──────────────────────┘

Логика группировки по run-tag (поле config.algorithm + run_tag) повторяет
референсный ноутбук ``maze_comet.ipynb``: берём все эксперименты проекта,
фильтруем по level (через тег или имя), агрегируем train/return_mean и
eval/return_mean по сидам, строим mean ± std.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

try:
    import comet_ml  # noqa: F401
    from comet_ml import API
except ImportError as err:
    print("[ERROR] установите comet_ml: pip install comet_ml", file=sys.stderr)
    raise


WORKSPACE = os.environ.get("COMET_WORKSPACE", "maxsir195")
PROJECT   = os.environ.get("COMET_MAZE_PROJECT", "diploma-maze-v3")
OUT_DIR   = Path(__file__).resolve().parent
LEVELS    = ("easy", "medium", "hard")

ALGO_GROUPS = {
    "dqn_vs_gamma_dqn":   ("dqn",        "gamma_dqn"),
    "ddqn_vs_gamma_ddqn": ("double_dqn", "gamma_double_dqn"),
}

METRICS = {"train": "train/return_mean", "eval": "eval/return_mean"}


def _load_metric(experiment, metric: str) -> tuple[np.ndarray, np.ndarray]:
    rows = experiment.get_metrics(metric) or []
    if not rows:
        return np.empty(0), np.empty(0)
    steps = np.array([int(r["step"]) for r in rows if r.get("step") is not None])
    vals  = np.array([float(r["metricValue"]) for r in rows if r.get("step") is not None])
    order = np.argsort(steps)
    return steps[order], vals[order]


def _agg_mean_std(all_steps: list[np.ndarray], all_vals: list[np.ndarray]):
    if not all_steps:
        return np.empty(0), np.empty(0), np.empty(0)
    grid = np.union1d(np.array([]), all_steps[0])
    for s in all_steps[1:]:
        grid = np.union1d(grid, s)
    mat = []
    for s, v in zip(all_steps, all_vals):
        if s.size == 0:
            continue
        mat.append(np.interp(grid, s, v))
    if not mat:
        return grid, np.empty(0), np.empty(0)
    M = np.stack(mat, axis=0)
    return grid, M.mean(0), M.std(0)


def gather(api: API, workspace: str, project: str, level: str, algo: str):
    exps = api.get(f"{workspace}/{project}")
    out = []
    for e in exps:
        try:
            params = {p["name"]: p["valueCurrent"] for p in (e.get_parameters_summary() or [])}
            tags = e.get_tags() or []
        except Exception:
            continue
        if params.get("algorithm", "") != algo:
            continue
        if level not in tags and level not in params.get("env_name", ""):
            continue
        out.append(e)
    return out


def build_panel(ax, api, level, algo_a, algo_b, metric_key, label_map):
    for algo, colour in [(algo_a, "C0"), (algo_b, "C1")]:
        exps = gather(api, WORKSPACE, PROJECT, level, algo)
        all_steps, all_vals = [], []
        for e in exps:
            s, v = _load_metric(e, METRICS[metric_key])
            if s.size:
                all_steps.append(s); all_vals.append(v)
        grid, mu, sd = _agg_mean_std(all_steps, all_vals)
        if grid.size == 0:
            continue
        ax.plot(grid, mu, color=colour, lw=1.8, label=label_map[algo])
        ax.fill_between(grid, mu - sd, mu + sd, color=colour, alpha=0.18)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)


def main():
    if "COMET_API_KEY" not in os.environ:
        raise SystemExit("[ERROR] задайте COMET_API_KEY в окружении")
    api = API()
    label_map = {
        "dqn": "DQN", "gamma_dqn": "Gamma-DQN",
        "double_dqn": "Double DQN", "gamma_double_dqn": "Gamma-DDQN",
    }

    for level in LEVELS:
        for phase in ("train", "eval"):
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
            for ax, (_, (a, b)) in zip(axes, ALGO_GROUPS.items()):
                build_panel(ax, api, level, a, b, phase, label_map)
                ax.set_xlabel("Шаг обучения")
                ax.set_title(f"{label_map[a]} vs {label_map[b]}  ({level}, {phase})")
            axes[0].set_ylabel({"train": "train/return_mean", "eval": "eval/return_mean"}[phase])
            fig.suptitle(f"Maze v3, {level}: mean ± std по сидам", y=1.02)
            fig.tight_layout()
            out = OUT_DIR / f"maze_{level}_v3_{phase}_4panel_mean_std.svg"
            fig.savefig(out, bbox_inches="tight")
            print("saved", out)
            plt.close(fig)


if __name__ == "__main__":
    main()
