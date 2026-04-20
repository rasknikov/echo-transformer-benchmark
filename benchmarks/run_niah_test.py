import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_NEEDLE = "Lily loves to drink cold milk and hates to eat hot soup."
DEFAULT_PROMPT_TAIL = "It was time for lunch. Mom asked Lily what she wanted. Lily loves to drink"

ARCHIVED_RESULTS = [
    {
        "position": 0.5,
        "hit": False,
        "hit_cold": False,
        "hit_milk": False,
        "generated": (
            ' the tree. She said, "I will be careful with your ball?" '
            'The bird said, "Yes, I will be friend." The bird said, "I will '
        ),
    },
    {
        "position": 0.9,
        "hit": False,
        "hit_cold": False,
        "hit_milk": False,
        "generated": (
            ' the toy and said, "You can have to my ball and started to make '
            'the ball and started to make the ball and said, "I will '
        ),
    },
]


def parse_positions(value):
    positions = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not positions:
        raise ValueError("at least one position is required")
    if any(position < 0.0 or position > 1.0 for position in positions):
        raise ValueError("positions must be between 0.0 and 1.0")
    return positions


def build_synthetic_haystack(token_count):
    return " ".join(f"story{i}" for i in range(token_count))


def insert_needle(haystack, needle, position):
    words = haystack.split()
    index = int(len(words) * position)
    return " ".join(words[:index] + [needle] + words[index:])


def score_generation(generated):
    text = generated.lower()
    hit_cold = "cold" in text
    hit_milk = "milk" in text
    return {
        "hit": hit_cold and hit_milk,
        "hit_cold": hit_cold,
        "hit_milk": hit_milk,
    }


def print_archived_report():
    print("NIAH Report (Archived)")
    print("----------------------")
    print("Model: private ECHO v2 checkpoint")
    print("Haystack length: 512")
    print(f"Needle: {DEFAULT_NEEDLE}")
    print(f"Prompt tail: {DEFAULT_PROMPT_TAIL}")
    print()
    print("Position | Hit | Hit cold | Hit milk | Generated prefix")
    print("-------- | --- | -------- | -------- | ----------------")
    for row in ARCHIVED_RESULTS:
        print(
            f"{row['position']:<8} | {row['hit']} | {row['hit_cold']} | "
            f"{row['hit_milk']} | {row['generated'][:96]}"
        )


def run_dry(args):
    positions = parse_positions(args.positions)
    haystack = build_synthetic_haystack(args.haystack_len)

    print("NIAH Dry Run")
    print("------------")
    print("This checks prompt construction only. It does not run a model.")
    print(f"haystack_len={args.haystack_len}")
    print(f"needle={args.needle}")
    print()

    for position in positions:
        context = insert_needle(haystack, args.needle, position)
        prompt = f"{context}\n\n{args.prompt_tail}"
        print(f"position={position}")
        print(f"prompt_chars={len(prompt)}")
        print(f"needle_present={args.needle in prompt}")
        print()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--haystack-len", type=int, default=512)
    parser.add_argument("--positions", type=str, default="0.5,0.9")
    parser.add_argument("--needle", type=str, default=DEFAULT_NEEDLE)
    parser.add_argument("--prompt-tail", type=str, default=DEFAULT_PROMPT_TAIL)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.report_only:
        print_archived_report()
        return
    run_dry(args)


if __name__ == "__main__":
    main()

