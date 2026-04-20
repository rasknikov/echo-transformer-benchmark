from io import BytesIO
import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


OUT_DIR = Path(__file__).resolve().parent


CHARTS = [
    {
        "filename": "stress_attention_memory.gif",
        "title": "Attention-only peak memory scaling",
        "subtitle": "CUDA T4, batch_size=2, d_model=176, heads=4",
        "contexts": [512, 1024, 2048, 4096, 8192],
        "echo": [31.6, 46.9, 73.8, 123.5, 228.0],
        "gpt": [54.5, 156.7, 550.5, 2110.3, 8329.8],
        "ylim": 9000,
        "oom_context": None,
    },
    {
        "filename": "stress_fullblock_memory.gif",
        "title": "Attention + FFN peak memory scaling",
        "subtitle": "CUDA T4, batch_size=2, d_model=176, heads=4, depth=4",
        "contexts": [512, 1024, 2048, 4096, 8192],
        "echo": [98.8, 176.0, 311.9, 577.1, 1116.6],
        "gpt": [130.3, 344.7, 1104.9, 3989.2, None],
        "ylim": 4300,
        "oom_context": 8192,
    },
]


FRAMES_PER_SEGMENT = 9
HOLD_FRAMES = 10
FRAME_DURATION_MS = 80


def interpolate_context(left, right, amount):
    left_log = math.log2(left)
    right_log = math.log2(right)
    return 2 ** (left_log + (right_log - left_log) * amount)


def visible_series(contexts, values, progress):
    if progress >= len(contexts) - 1:
        return [
            (context, value)
            for context, value in zip(contexts, values)
            if value is not None
        ]

    segment = int(math.floor(progress))
    amount = progress - segment

    points = [
        (context, value)
        for context, value in zip(contexts[: segment + 1], values[: segment + 1])
        if value is not None
    ]

    current_value = values[segment]
    next_value = values[segment + 1]

    if current_value is None or next_value is None:
        return points

    current_context = interpolate_context(
        contexts[segment],
        contexts[segment + 1],
        amount,
    )
    current_y = current_value + (next_value - current_value) * amount

    if amount > 0:
        points.append((current_context, current_y))

    return points


def render_frame(chart, progress):
    contexts = chart["contexts"]
    echo = chart["echo"]
    gpt = chart["gpt"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=120)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    visible_echo_pairs = visible_series(contexts, echo, progress)
    visible_gpt_pairs = visible_series(contexts, gpt, progress)

    if visible_echo_pairs:
        echo_contexts, echo_values = zip(*visible_echo_pairs)
        ax.plot(
            echo_contexts,
            echo_values,
            color="#10b981",
            linewidth=3,
            marker="o",
            markersize=6,
            label="ECHO",
        )

    if visible_gpt_pairs:
        gpt_contexts, gpt_values = zip(*visible_gpt_pairs)
        ax.plot(
            gpt_contexts,
            gpt_values,
            color="#ef4444",
            linewidth=3,
            marker="o",
            markersize=6,
            label="GPT baseline",
        )

    if chart["oom_context"] is not None and progress >= len(contexts) - 1:
        oom_x = chart["oom_context"]
        oom_y = chart["ylim"] * 0.92
        ax.scatter([oom_x], [oom_y], color="#991b1b", marker="x", s=120, linewidths=3)
        ax.annotate(
            "GPT OOM",
            xy=(oom_x, oom_y),
            xytext=(-74, -8),
            textcoords="offset points",
            fontsize=10,
            color="#991b1b",
            weight="bold",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(contexts)
    ax.set_xticklabels([str(context) for context in contexts])
    ax.set_xlim(430, 9800)
    ax.set_ylim(0, chart["ylim"])

    ax.set_title(chart["title"], fontsize=16, weight="bold", pad=16)
    ax.text(
        0.5,
        1.01,
        chart["subtitle"],
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    ax.set_xlabel("Context size (tokens, log2 axis)", fontsize=11)
    ax.set_ylabel("Peak memory (MB)", fontsize=11)
    ax.grid(True, which="major", color="#cbd5e1", linewidth=0.8, alpha=0.7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94a3b8")
    ax.spines["bottom"].set_color("#94a3b8")
    ax.tick_params(colors="#334155")

    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("P", palette=Image.ADAPTIVE)


def build_gif(chart):
    frames = []
    max_progress = len(chart["contexts"]) - 1

    for step in range(max_progress * FRAMES_PER_SEGMENT + 1):
        progress = step / FRAMES_PER_SEGMENT
        frames.append(render_frame(chart, progress))

    frames.extend([frames[-1]] * HOLD_FRAMES)

    output_path = OUT_DIR / chart["filename"]
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_DURATION_MS,
        loop=0,
        optimize=True,
    )
    return output_path


def main():
    for chart in CHARTS:
        output_path = build_gif(chart)
        print(f"created {output_path}")


if __name__ == "__main__":
    main()
