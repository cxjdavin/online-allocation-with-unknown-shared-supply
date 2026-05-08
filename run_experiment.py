# Standard library imports
import csv
import os
import json
import sys
from multiprocessing import Pool

from collections import defaultdict
from pathlib import Path

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from matplotlib.colors import to_rgb

# Local imports
from ossa_environment import OSSA
from taxi_instance import create_taxi_instance

# ALL_RHO = [0.25, 0.5, 0.75, 1]
ALL_RHO = np.arange(0.1, 1.3, 0.1)
POLICIES_TO_TEST = [
    "OPT",
    "GPA",
    "AlwaysFill",
    "RhoGreedy",
    "RhoCoinFlip",
    "Backlog",
    "LA_GPA_0.3_0",
    "LA_GPA_0.15_0",
    "LA_GPA_0.01_0",
    "LA_GPA_0.15_10",
    "LA_GPA_0.3_10",
    "LA_GPA_0.01_10"
]
LABELS = {
    "OPT":              "OPT",
    "GPA":              "GPA",
    "AlwaysFill":       "AlwaysFill",
    "RhoGreedy":        r"$\rho$-Greedy",
    "RhoCoinFlip":      r"$\rho$-CoinFlip",
    "Backlog":          "Backlog",
    "LA_GPA_0.3_0":     r'LA-GPA(0.3) with $\eta = 0$',
    "LA_GPA_0.15_0":    r'LA-GPA(0.15) with $\eta = 0$',
    "LA_GPA_0.01_0":    r'LA-GPA(0.01) with $\eta = 0$',
    "LA_GPA_0.3_10":    r'LA-GPA(0.3) with $\eta = 10s$',
    "LA_GPA_0.15_10":   r'LA-GPA(0.15) with $\eta = 10s$',
    "LA_GPA_0.01_10":   r'LA-GPA(0.01) with $\eta = 10s$'
}
LINESTYLES = {
    "OPT":              '--',
    "GPA":              '-',
    "AlwaysFill":       '-',
    "RhoGreedy":        '-',
    "RhoCoinFlip":      '-',
    "Backlog":          '-',
    "LA_GPA_0.3_0":     ':',
    "LA_GPA_0.15_0":    ':',
    "LA_GPA_0.01_0":    ':',
    "LA_GPA_0.3_10":    '-.',
    "LA_GPA_0.15_10":   '-.',
    "LA_GPA_0.01_10":   '-.'
}
error_0_palette = plt.get_cmap('YlGnBu')(np.linspace(0.3, 0.6, 3))
error_10_palette = plt.get_cmap('YlOrBr')(np.linspace(0.3, 0.6, 3))
COLORS = {
    "OPT":              'black',
    "GPA":              'blue',
    "AlwaysFill":       '#D63384',
    "RhoGreedy":        '#AFB42B',
    "RhoCoinFlip":      '#009E73',
    "Backlog":          '#999999',
    "LA_GPA_0.3_0":     error_0_palette[0],
    "LA_GPA_0.15_0":    error_0_palette[1],
    "LA_GPA_0.01_0":    error_0_palette[2],
    "LA_GPA_0.3_10":    error_10_palette[0],
    "LA_GPA_0.15_10":   error_10_palette[1],
    "LA_GPA_0.01_10":   error_10_palette[2]
}
MARKERS = {
    "OPT":              'x',
    "GPA":              'o',
    "AlwaysFill":       '',
    "RhoGreedy":        '',
    "RhoCoinFlip":      '',
    "Backlog":          '',
    "LA_GPA_0.3_0":     '',
    "LA_GPA_0.15_0":    '',
    "LA_GPA_0.01_0":    '',
    "LA_GPA_0.3_10":    '',
    "LA_GPA_0.15_10":   '',
    "LA_GPA_0.01_10":   ''
}

def _single_synthetic_run(args: tuple) -> tuple:
    run_idx, T, n, a, beta_b, rng_seed = args
    rng = np.random.default_rng(rng_seed + run_idx)
    w = rng.beta(a=a, b=beta_b, size=n).astype(np.float64)
    c = 10 * np.ones(n, dtype=np.int_)
    b = rng.poisson(10, n).astype(np.int_)
    all_demands = np.minimum(
        b,
        rng.poisson(b, (T, n)).astype(np.int_)
    )
    p = 1e-6 + np.max(w / c)
    run_out = defaultdict(dict)
    for rho in ALL_RHO:
        s = int(rho * (np.sum(all_demands) - np.sum(b)))
        ossa = OSSA(n, p, w, b, c, s, all_demands)
        for policy in POLICIES_TO_TEST:
            run_out[rho][policy] = ossa.run_policy(policy)
    return run_idx, run_out

def run_synthetic(
    num_runs: int,
    T: int,
    n: int,
    a: float,
    b: float,
    processes: int = 1,
    rng_seed: int = 42
) -> dict:
    output = defaultdict(lambda: defaultdict(dict))
    tasks = [(i, T, n, a, b, rng_seed) for i in range(num_runs)]
    with Pool(processes=processes) as pool:
        for run_idx, run_out in tqdm(
            pool.imap(_single_synthetic_run, tasks),
            total=num_runs,
            desc="Synthetic runs",
        ):
            output[run_idx] = run_out
    return output

def run_taxi():
    w, all_demands = create_taxi_instance()
    n = len(w)
    c = np.ones(n, dtype=np.int_)
    b = np.max(all_demands, axis=0)
    p = 1e-6 + np.max(w / c)
    output = defaultdict(dict)
    for rho in ALL_RHO:
        s = int(rho * (np.sum(all_demands) - np.sum(b)))
        ossa = OSSA(n, p, w, b, c, s, all_demands)
        for policy in POLICIES_TO_TEST:
            output[rho][policy] = ossa.run_policy(policy)
    return {0: output}

def plot(output: dict, num_runs: int, params: dict = None) -> None:
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(30,5), sharex=True)
    plt.subplots_adjust(wspace=0.25)
    all_lines = []

    if params is not None:
        T = params['T']
        n = params['n']
        a = params['a']
        b = params['b']
    if params is not None:
        plt.suptitle(fr"Synthetic over {num_runs} runs with $T$ = {T}, $n$ = {n}, weights drawn from $\beta({a}, {b})$", y=1.1, fontsize=40)
        plot_fname = f"plots/synthetic_{num_runs}_{T}_{n}_{a}_{b}.png"
        axes[1].set_ylim(0.99, 2)
        axes[2].set_ylim(0.99, 2)
    else:
        plt.suptitle(fr"Real-world inspired experiments using NYC taxi dataset", y=1.1, fontsize=40)
        plot_fname = f"plots/taxi.png"
        axes[1].set_ylim(0.99, 1.4)
        axes[2].set_ylim(0.99, 1.4)
    axes[0].ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    axes[0].yaxis.get_offset_text().set_fontsize(25)
    axes[0].set_ylabel("Cost incurred", fontsize=30)
    axes[1].set_ylabel("cost(ALG) / cost(OPT)", fontsize=30)
    axes[2].set_ylabel("cost(ALG) / cost(OPT)", fontsize=30)
    
    num_runs = len(output.keys())
    for col_idx in range(3):
        for policy_idx in range(len(POLICIES_TO_TEST)):
            policy = POLICIES_TO_TEST[policy_idx]
            
            if col_idx == 0:
                policy_outputs = np.array([
                    [
                        output[str(run_idx)][str(rho)][policy]["total"]
                        for rho in ALL_RHO
                    ]
                    for run_idx in range(num_runs)
                ])
            elif col_idx == 1 and policy[:6] != "LA_GPA":
                policy_outputs = np.array([
                    [
                        output[str(run_idx)][str(rho)][policy]["total"] / output[str(run_idx)][str(rho)]["OPT"]["total"]
                        for rho in ALL_RHO
                    ]
                    for run_idx in range(num_runs)
                ])
            elif col_idx == 2 and (policy == "OPT" or policy == "GPA" or policy[:6] == "LA_GPA"):
                policy_outputs = np.array([
                    [
                        output[str(run_idx)][str(rho)][policy]["total"] / output[str(run_idx)][str(rho)]["OPT"]["total"]
                        for rho in ALL_RHO
                    ]
                    for run_idx in range(num_runs)
                ])

            mean = np.mean(policy_outputs, axis=0)
            std_err = np.std(policy_outputs, axis=0) / np.sqrt(num_runs)
            line_handle, = axes[col_idx].plot(
                ALL_RHO,
                mean,
                label=LABELS[policy],
                ls=LINESTYLES[policy],
                color=COLORS[policy],
                marker=MARKERS[policy],
                lw=5,
                markersize=15,
                markerfacecolor="white",
                markeredgewidth=2,
                alpha=1.0 if (policy == "OPT" or policy == "GPA") else 0.7,
                zorder=len(POLICIES_TO_TEST) - policy_idx # So that OPT and GPA appears above the others
            )
            base_color = to_rgb(line_handle.get_color())
            fill_color = 0.5 * np.array(base_color) + 0.5 * np.array([1.0, 1.0, 1.0])
            axes[col_idx].fill_between(ALL_RHO, mean - std_err, mean + std_err, color=fill_color, alpha=0.4)
            all_lines.append(line_handle)
        axes[col_idx].tick_params(labelbottom=True, labelleft=True, labelsize=25)

    plt.xlim(0.1, 1.2)
    plt.xticks(np.arange(0.1, 1.3, 0.2))
    fig.supxlabel(r"Fraction of demand that is available as supply $\rho \in \{0.1, 0.2, ..., 1.1\}$, where $s = \rho \cdot \sum_i D_i$", y=-0.18, fontsize=30)
    fig.legend(all_lines, LABELS.values(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, -0.2), fontsize=30)
    os.makedirs(os.path.dirname(plot_fname), exist_ok=True)
    plt.savefig(plot_fname, dpi=300, bbox_inches = 'tight')

def plot_main_paper():
    outputs = []
    synthetic_fname = f"results/synthetic_30_10000_50_0.5_0.5.json"
    with open(synthetic_fname, 'r') as f:
        outputs.append(json.load(f))
    taxi_fname = f"results/real_world.json"
    with open(taxi_fname, 'r') as f:
        outputs.append(json.load(f))

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(30,10), sharex=True)
    plt.subplots_adjust(wspace=0.25, hspace=0.25)
    all_lines = []
    axes[0, 1].set_ylim(0.99, 2)
    axes[0, 2].set_ylim(0.99, 2)
    axes[1, 1].set_ylim(0.99, 1.4)
    axes[1, 2].set_ylim(0.99, 1.4)
    for idx in range(2):
        axes[idx, 0].ticklabel_format(style='sci', axis='y', scilimits=(0,0))
        axes[idx, 0].yaxis.get_offset_text().set_fontsize(25)
        output = outputs[idx]
        num_runs = len(output.keys())
        for col_idx in range(3):
            for policy_idx in range(len(POLICIES_TO_TEST)):
                policy = POLICIES_TO_TEST[policy_idx]
                
                if col_idx == 0:
                    policy_outputs = np.array([
                        [
                            output[str(run_idx)][str(rho)][policy]["total"]
                            for rho in ALL_RHO
                        ]
                        for run_idx in range(num_runs)
                    ])
                elif col_idx == 1 and policy[:6] != "LA_GPA":
                    policy_outputs = np.array([
                        [
                            output[str(run_idx)][str(rho)][policy]["total"] / output[str(run_idx)][str(rho)]["OPT"]["total"]
                            for rho in ALL_RHO
                        ]
                        for run_idx in range(num_runs)
                    ])
                elif col_idx == 2 and (policy == "OPT" or policy == "GPA" or policy[:6] == "LA_GPA"):
                    policy_outputs = np.array([
                        [
                            output[str(run_idx)][str(rho)][policy]["total"] / output[str(run_idx)][str(rho)]["OPT"]["total"]
                            for rho in ALL_RHO
                        ]
                        for run_idx in range(num_runs)
                    ])

                mean = np.mean(policy_outputs, axis=0)
                std_err = np.std(policy_outputs, axis=0) / np.sqrt(num_runs)
                line_handle, = axes[idx, col_idx].plot(
                    ALL_RHO,
                    mean,
                    label=LABELS[policy],
                    ls=LINESTYLES[policy],
                    color=COLORS[policy],
                    marker=MARKERS[policy],
                    lw=5,
                    markersize=15,
                    markerfacecolor="white",
                    markeredgewidth=2,
                    alpha=1.0 if (policy == "OPT" or policy == "GPA") else 0.7,
                    zorder=len(POLICIES_TO_TEST) - policy_idx # So that OPT and GPA appears above the others
                )
                base_color = to_rgb(line_handle.get_color())
                fill_color = 0.5 * np.array(base_color) + 0.5 * np.array([1.0, 1.0, 1.0])
                axes[idx, col_idx].fill_between(ALL_RHO, mean - std_err, mean + std_err, color=fill_color, alpha=0.4)
                all_lines.append(line_handle)
            axes[idx, col_idx].tick_params(labelbottom=True, labelleft=True, labelsize=25)

    plt.xlim(0.1, 1.2)
    plt.xticks(np.arange(0.1, 1.3, 0.2))
    fig.supxlabel(r"Fraction of demand that is available as supply $\rho \in \{0.1, 0.2, ..., 1.1\}$, where $s = \rho \cdot \sum_i D_i$", y=-0.04, fontsize=35)
    fig.text(0.10, 0.5, "Cost incurred", va='center', rotation='vertical', fontsize=35)
    fig.text(0.36, 0.5, "cost(ALG) / cost(OPT)", va='center', rotation='vertical', fontsize=35)
    fig.text(0.64, 0.5, "cost(ALG) / cost(OPT)", va='center', rotation='vertical', fontsize=35)
    fig.legend(all_lines, LABELS.values(), loc='upper center', ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=30)

    plt.suptitle(fr"Empirical experiments on synthetic and real-world taxi dataset", fontsize=40)
    plot_fname = f"plots/main_paper.png"
    os.makedirs(os.path.dirname(plot_fname), exist_ok=True)
    plt.savefig(plot_fname, dpi=300, bbox_inches = 'tight')

"""

"""
if __name__ == "__main__":
    print(sys.argv)
    mode = int(sys.argv[1])
    if mode == 1:
        num_runs = int(sys.argv[2])
        T = int(sys.argv[3])
        n = int(sys.argv[4])
        a = float(sys.argv[5])
        b = float(sys.argv[6])
        print(fr"mode: Synthetic, num_runs: {num_runs}, T: {T}, n: {n}, weights from $\beta({a},{b})$")

        fname = f"results/synthetic_{num_runs}_{T}_{n}_{a}_{b}.json"
        if not os.path.isfile(fname):
            output = run_synthetic(num_runs, T, n, a, b, processes=10)
            path = Path(fname)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(fname, 'w') as f:
                json.dump(output, f)
        with open(fname, 'r') as f:
            output = json.load(f)
        plot(output, num_runs, params={
            'num_runs': num_runs,
            'T': T,
            'n': n,
            'a': a,
            'b': b
        })
    elif mode == 2:
        print(f"Real-world instance")
        fname = f"results/real_world.json"
        if not os.path.isfile(fname):
            output = run_taxi()
            path = Path(fname)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(fname, 'w') as f:
                json.dump(output, f)
        with open(fname, 'r') as f:
            output = json.load(f)
        plot(output, num_runs=1)
    elif mode == 3:
        print(f"Plot main paper")
        plot_main_paper()
    else:
        raise NotImplementedError
