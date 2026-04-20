# NIAH Report

Archived Needles In A Haystack result for a private ECHO v2 checkpoint.

## Objective

Evaluate whether the model can recover a unique inserted fact from a longer context.

## Configuration

- date: 2026-04-02
- model: private ECHO v2 checkpoint
- d_model: 144
- depth: 6
- heads: 8
- haystack_len: 512
- needle: "Lily loves to drink cold milk and hates to eat hot soup."
- prompt tail: "It was time for lunch. Mom asked Lily what she wanted. Lily loves to drink"

## Results

| Needle position | hit | hit_cold | hit_milk | Generated prefix |
| --- | --- | --- | --- | --- |
| 0.5 | False | False | False | "the tree. She said, "I will be careful with your ball?" The bird said, "Yes, I will be friend." |
| 0.9 | False | False | False | "the toy and said, "You can have to my ball and started to make the ball and started to make the ball" |

## Interpretation

The checkpoint did not recover the central fact in this NIAH setup. The generated continuations followed a story-like distribution but ignored the inserted information.

The ECHO implementation and checkpoint used for this report are not included in this public layout.

