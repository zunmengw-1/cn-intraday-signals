"""从归档的 benchmark_v1 JSON 摘要生成论文级静态实证图表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY = "#1E3A5F"
STEEL = "#4A7C9B"
TEAL = "#2E7D6B"
AMBER = "#C86D3B"
CRIMSON = "#9B2C2C"
SLATE = "#94A3B8"
DARK = "#1F2937"
GRID = "#E5E7EB"


def _apply_style() -> None:
    """配置统一克制的学术研究图表样式。"""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "text.color": DARK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    """隐藏上边框和右边框，保持版面简洁。"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _load_json(path: Path) -> dict:
    """读取 UTF-8 JSON 文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_exp1_and_sealed(exp1: dict, sealed: dict, out_path: Path) -> None:
    """绘制图 1：Exp 1 六家族特征升级对比 + 2026 H2 封存盲测对比。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    arches = [
        ("shallow_mlp", "Shallow\nMLP"),
        ("res_mlp", "ResMLP"),
        ("tcn16", "TCN-16"),
        ("tcn32", "TCN-32"),
        ("gru48", "GRU-48"),
        ("lgbm", "LightGBM"),
    ]
    raw_cs = [exp1["val_h1"][f"{a}__raw6__s202601"]["summary"]["cs_rank_ic"] for a, _ in arches]
    v2_cs = [exp1["val_h1"][f"{a}__derived10_v2__s202601"]["summary"]["cs_rank_ic"] for a, _ in arches]
    rev3_h1 = exp1["val_h1"]["base__rev_3m"]["summary"]["cs_rank_ic"]

    x1 = np.arange(len(arches))
    w1 = 0.36
    b1 = ax1.bar(x1 - w1 / 2, raw_cs, width=w1, color=SLATE, label="raw6 (6-ch relative)")
    b2 = ax1.bar(x1 + w1 / 2, v2_cs, width=w1, color=NAVY, label="derived10_v2 (10-ch causal)")
    ax1.axhline(rev3_h1, color=AMBER, linestyle=":", linewidth=1.3, label=f"Rev-3m baseline ({rev3_h1:.4f})")
    for bars, dx in ((b1, -0.05), (b2, 0.05)):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2 + dx, val + 0.0010, f"{val:.4f}", ha="center", va="bottom", fontsize=6.7)
    ax1.set_xticks(x1, [lbl for _, lbl in arches], fontsize=8.8)
    ax1.set_ylim(0.0, 0.075)
    ax1.set_ylabel("Cross-Sectional Rank IC", fontsize=9.5)
    ax1.set_title("A. Feature Upgrade Across 6 Model Families\n(2026 H1 Validation, 116 Days)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    _clean_spines(ax1)

    models = [
        ("base__rev_3m", "Rev-3m"),
        ("ref__tcn16_raw6", "TCN-16\n(raw6)"),
        ("exp1__res_mlp_derived10_v2", "ResMLP\n(v2)"),
        ("exp1__lgbm_derived10_v2", "LGBM\n(v2)"),
        ("exp1__gru48_derived10_v2", "GRU-48\n(v2)"),
        ("exp1__tcn32_derived10_v2", "TCN-32\n(v2)"),
    ]
    se = sealed["sealed_eval"]
    cs_t1 = [se[k]["summary"]["cs_rank_ic"] for k, _ in models]
    cs_t2 = [se[k]["summary"]["delay_t_plus_2"]["cs_rank_ic"] for k, _ in models]
    ts_t1 = [se[k]["summary"]["ts_rank_ic"] for k, _ in models]

    x2 = np.arange(len(models))
    w2 = 0.26
    g1 = ax2.bar(x2 - w2, cs_t1, width=w2, color=NAVY, label="CS Rank IC (t+1)")
    g2 = ax2.bar(x2, cs_t2, width=w2, color=STEEL, label="CS Rank IC (t+2 delay)")
    g3 = ax2.bar(x2 + w2, ts_t1, width=w2, color=AMBER, label="TS Rank IC (t+1)")
    for bars in (g1, g2, g3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.0010, f"{val:.3f}", ha="center", va="bottom", fontsize=6.7)
    ax2.set_xticks(x2, [lbl for _, lbl in models], fontsize=8.6)
    ax2.set_ylim(0.0, 0.083)
    ax2.set_ylabel("Spearman Rank IC", fontsize=9.5)
    ax2.set_title("B. One-Shot Sealed Blind Test & 1-Min Delay\n(2026 H2, 82 Days, 42.98M Candidates)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)
    _clean_spines(ax2)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_tiers_and_attribution(exp1: dict, sealed: dict, out_path: Path) -> None:
    """绘制图 2：2026 H2 价位分层 CS/TS 分化与 LightGBM 特征增益归因。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)

    tiers = [("lt5", "<5"), ("5_15", "5-15"), ("15_50", "15-50"), ("ge50", ">=50")]
    xt = np.arange(len(tiers))
    se = sealed["sealed_eval"]
    series = [
        ("exp1__tcn32_derived10_v2", "TCN-32 (v2)", NAVY, "o"),
        ("exp1__lgbm_derived10_v2", "LightGBM (v2)", TEAL, "s"),
        ("base__rev_3m", "Rev-3m", AMBER, "^"),
    ]
    for key, label, color, marker in series:
        cs_vals = [se[key]["summary"]["price_tiers"][tk]["cs_rank_ic"] for tk, _ in tiers]
        ts_vals = [se[key]["summary"]["price_tiers"][tk]["ts_rank_ic"] for tk, _ in tiers]
        ax1.plot(xt, cs_vals, marker=marker, linewidth=2.0, color=color, label=f"{label} CS IC")
        ax1.plot(xt, ts_vals, marker=marker, linewidth=1.6, linestyle="--", color=color, alpha=0.82, label=f"{label} TS IC")

    ax1.annotate(
        "Tick-size bounce (>20 bp tick)\n1-tick taker slip: -16.9 to -20.6 bp",
        xy=(0, 0.0858),
        xytext=(0.12, 0.048),
        fontsize=7.7,
        color=CRIMSON,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.0},
    )
    ax1.annotate(
        "Low relative tick (<2 bp)\nStrongest within-stock TS IC (0.0427)",
        xy=(3, 0.0427),
        xytext=(1.32, 0.0085),
        fontsize=7.7,
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#ECFDF5", "edgecolor": "#A7F3D0"},
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
    )
    ax1.set_xticks(xt, [f"{lbl} CNY" for _, lbl in tiers], fontsize=9.0)
    ax1.set_ylim(0.0, 0.102)
    ax1.set_ylabel("Spearman Rank IC", fontsize=9.5)
    ax1.set_title("A. Diverging CS vs. TS Signal by Stock Price Tier\n(2026 H2 Sealed Blind Test, 82 Days)", fontsize=10.4, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)
    _clean_spines(ax1)

    lag_gain = exp1["lgbm_info"]["lgbm__derived10_v2__s202601"]["lag_gain"]
    by_ch = lag_gain["by_channel"]
    ch_items = sorted(by_ch.items(), key=lambda kv: kv[1], reverse=True)
    ch_names = [k for k, _ in ch_items][::-1]
    ch_pcts = [v * 100.0 for _, v in ch_items][::-1]
    colors = [NAVY if p >= 8.5 else (STEEL if p >= 4.0 else SLATE) for p in ch_pcts]

    y2 = np.arange(len(ch_names))
    bars = ax2.barh(y2, ch_pcts, color=colors, height=0.68)
    for bar, pct in zip(bars, ch_pcts, strict=True):
        ax2.text(pct + 0.45, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center", ha="left", fontsize=8.0)

    by_lag = lag_gain["by_lag"]
    lag0 = by_lag["lag0"] * 100.0
    lag1_4 = sum(by_lag[f"lag{i}"] for i in range(1, 5)) * 100.0
    lag5_29 = sum(by_lag[f"lag{i}"] for i in range(5, 30)) * 100.0
    clock = (by_ch["is_afternoon"] + by_ch["session_progress"]) * 100.0
    ax2.text(
        0.97,
        0.10,
        f"Lag Gain Decomposition\n• lag 0 (latest bar): {lag0:.1f}%\n• lag 1–4 (2–5m): {lag1_4:.1f}%\n• lag 5–29 (6–30m): {lag5_29:.1f}%\n• intraday clock: {clock:.1f}%",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax2.set_yticks(y2, ch_names, fontsize=8.6)
    ax2.set_xlim(0.0, 34.5)
    ax2.set_xlabel("Share of Total Split Gain (%)", fontsize=9.5)
    ax2.set_title("B. LightGBM (derived10_v2) Channel & Lag Attribution\n(Top-4 Non-Overlapping Channels = 63.4% Gain)", fontsize=10.4, fontweight="bold", pad=10)
    _clean_spines(ax2)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_exp2_space_vs_time(exp2: dict, out_path: Path) -> None:
    """绘制图 3：Exp 2 七臂空间换时间对照与 19 只自然冷启动次新股外推。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=300, sharey=True)

    rows = [
        ("arm5_own_mismatch", "Mismatch Single-Stock Probe (arm5)", SLATE, False),
        ("arm2_own_only_3y", "Target Own 3Y History Only (arm2)", "#64748B", False),
        ("arm1b_recent_others_1q", "Zero-Shot: All Others 1Q (arm1b)", STEEL, False),
        ("arm1a_others_3y", "Zero-Shot: All Others 3Y (arm1a)", STEEL, False),
        ("arm1c_recent_peer_1q", "Zero-Shot: Same-Tier Peers 1Q (arm1c)", NAVY, False),
        ("arm4_pooled_own_ft", "Pooled 3Y + L2=0.01 Own FT (arm4)", TEAL, False),
        ("arm3_pooled_all_3y", "Pooled All-Market 3Y (arm3)", TEAL, False),
        ("arm3_pooled_all_3y", "19 Cold-Start IPOs Zero-Shot (arm3)", AMBER, True),
    ]
    y = np.arange(len(rows))
    ts_ics, p5_p1s, labels, colors = [], [], [], []
    for key, label, color, is_cold in rows:
        src = exp2["cold_start_eval"]["val_q2"] if is_cold else exp2["val_q2"]
        s = src[key]["summary"]
        ts_ics.append(s["ts_rank_ic"])
        p5_p1s.append(s["ts_p5_minus_p1_bp"])
        labels.append(label)
        colors.append(color)

    b1 = ax1.barh(y, ts_ics, color=colors, height=0.64)
    for bar, val in zip(b1, ts_ics, strict=True):
        ax1.text(val + 0.0012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", ha="left", fontsize=8.4)
    ax1.axhline(6.5, color="#CBD5E1", linestyle="-", linewidth=1.0)
    ax1.set_yticks(y, labels, fontsize=8.8)
    ax1.set_xlim(0.0, 0.092)
    ax1.set_xlabel("Within-Stock TS Rank IC (2026 Q2)", fontsize=9.5)
    ax1.set_title("A. Within-Stock Temporal Ranking (TS Rank IC)", fontsize=10.4, fontweight="bold", pad=10)
    _clean_spines(ax1)

    b2 = ax2.barh(y, p5_p1s, color=colors, height=0.64)
    for bar, val in zip(b2, p5_p1s, strict=True):
        ax2.text(val + 0.05, bar.get_y() + bar.get_height() / 2, f"+{val:.2f} bp", va="center", ha="left", fontsize=8.4)
    ax2.axhline(6.5, color="#CBD5E1", linestyle="-", linewidth=1.0)
    ax2.set_xlim(0.0, 3.25)
    ax2.set_xlabel("Causal Within-Stock TS P5-P1 Spread (bp, Q1 Prior)", fontsize=9.5)
    ax2.set_title("B. Causal Intraday Spread (TS P5-P1)", fontsize=10.4, fontweight="bold", pad=10)
    _clean_spines(ax2)

    drift = exp2["space_vs_time_drift"]
    d_time_w1 = drift["d_time_w1_mean"]
    d_space_w1 = drift["d_space_w1_mean"]
    fig.suptitle(
        f"Space-for-Time Generalization (TCN-32 + derived10_v2, 2026 Q2)  |  "
        f"arm1c vs. arm2: +134% (p = 2.28e-21)  |  D_time(W1) = {d_time_w1:.4f} > D_space(W1) = {d_space_w1:.4f}",
        fontsize=10.2,
        fontweight="bold",
        y=0.97,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=1.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_exp3d_drift(drift_data: dict, out_path: Path) -> None:
    """绘制图 4：Exp 3D 14 季度波动率、协变量漂移 PSI 与反转因子状态轨迹。"""
    quarters = drift_data["quarters"]
    q_labels = [q["quarter"] for q in quarters]
    x = np.arange(len(q_labels))
    vols = [q["target_std_bp"] for q in quarters]
    psis = [q["psi_vs_first"] for q in quarters]
    rev3_cs = [q["rev_3m_cs_ic"] for q in quarters]
    rev30_ts = [q["rev_30m_ts_ic"] for q in quarters]
    rev3_ts = [q["rev_3m_ts_ic"] for q in quarters]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 5.8), dpi=300, sharex=True)

    for ax in (ax1, ax2):
        ax.axvspan(3.6, 4.4, color="#FEE2E2", alpha=0.55, zorder=0)
        ax.axvspan(6.6, 7.4, color="#FEF3C7", alpha=0.65, zorder=0)

    ax1.bar(x, vols, width=0.52, color="#CBD5E1", edgecolor="#94A3B8", linewidth=0.7, label="1-min Return Std (bp)")
    ax1.set_ylim(10.0, 22.5)
    ax1.set_ylabel("1-Min Return Std (bp)", fontsize=9.3, color=DARK)
    _clean_spines(ax1)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, psis, color=CRIMSON, marker="o", linewidth=2.0, label="Covariate PSI vs. 2023Q1")
    ax1_r.set_ylim(-0.005, 0.130)
    ax1_r.set_ylabel("Covariate PSI (vs. 2023Q1)", fontsize=9.3, color=CRIMSON)
    ax1_r.tick_params(axis="y", colors=CRIMSON)
    ax1_r.annotate(
        "2024Q1 Micro-Cap\nLiquidity Shock (PSI=0.098)",
        xy=(4, psis[4]),
        xytext=(0.45, 0.093),
        fontsize=8.0,
        color=CRIMSON,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.0},
    )
    ax1_r.annotate(
        "2024Q4 Trend Regime\n(Std=19.7 bp, PSI=0.090)",
        xy=(7, psis[7]),
        xytext=(7.65, 0.068),
        fontsize=8.0,
        color=AMBER,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFBEB", "edgecolor": "#FDE68A"},
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.0},
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)
    ax1.set_title("14-Quarter Market Regime & Feature Distribution Drift (2023Q1 – 2026Q2)", fontsize=10.8, fontweight="bold", pad=10)

    ax2.axhline(0.0, color="#64748B", linewidth=1.0, linestyle="-")
    ax2.plot(x, rev3_cs, color=NAVY, marker="o", linewidth=1.9, label="Rev-3m CS Rank IC")
    ax2.plot(x, rev30_ts, color=TEAL, marker="s", linewidth=1.9, label="Rev-30m TS Rank IC")
    ax2.plot(x, rev3_ts, color=AMBER, marker="^", linewidth=1.5, linestyle="--", label="Rev-3m TS Rank IC")
    ax2.annotate(
        "Reversal sign-flip:\nRev-30m TS IC = -0.0524\nRev-3m TS IC = -0.1147",
        xy=(7, rev30_ts[7]),
        xytext=(8.25, -0.095),
        fontsize=8.0,
        color=DARK,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFBEB", "edgecolor": "#FDE68A"},
        arrowprops={"arrowstyle": "->", "color": DARK, "lw": 1.0},
    )
    ax2.set_xticks(x, q_labels, fontsize=8.8)
    ax2.set_ylim(-0.135, 0.10)
    ax2.set_ylabel("Benchmark Spearman Rank IC", fontsize=9.3)
    ax2.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)
    _clean_spines(ax2)

    fig.tight_layout(pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """解析参数并生成四张实证汇总图。"""
    parser = argparse.ArgumentParser(description="Generate static benchmark figures from archived JSON reports.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/benchmark_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    _apply_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exp1 = _load_json(args.reports_dir / "exp1_summary.json")
    exp2 = _load_json(args.reports_dir / "exp2_summary.json")
    sealed = _load_json(args.reports_dir / "sealed_test_summary.json")
    drift = _load_json(args.reports_dir / "exp3d_quarterly_drift.json")

    _plot_exp1_and_sealed(exp1, sealed, args.output_dir / "exp1_cross_family.png")
    _plot_tiers_and_attribution(exp1, sealed, args.output_dir / "price_tiers_and_friction.png")
    _plot_exp2_space_vs_time(exp2, args.output_dir / "exp2_space_vs_time.png")
    _plot_exp3d_drift(drift, args.output_dir / "exp3d_quarterly_drift.png")
    print(f"Generated 4 figures in {args.output_dir}")


if __name__ == "__main__":
    main()
