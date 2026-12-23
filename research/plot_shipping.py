"""Render the README's paired comparison directly from the saved shipping runs."""

import argparse
import json
from pathlib import Path

from compare import compare, load


def render(data):
    rows = data["pairs"]
    height = 143 + 32 * len(rows)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 890 {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Shipping task scores by seed</title>',
        f'<desc id="desc">Batch ten scored higher on {data["wins"]} of {len(rows)} paired seeds. '
        "Each line connects one pair of scores. A ring represents three examples, a filled circle ten.</desc>",
        "<style>text {font: 15px system-ui,sans-serif; fill:#344761} .value {font: 15px monospace} "
        ".heading {font:bold 21px system-ui,sans-serif}</style>",
        f'<rect width="890" height="{height}" fill="#f7f9fc" rx="12"/>',
        '<text x="26" y="38" class="heading">Shipping score by seed</text>',
        '<circle cx="424" cy="31" r="6" stroke="#4a5a73" stroke-width="2.5" fill="#fff"/>',
        '<text x="440" y="37">3 examples</text>',
        '<circle cx="577" cy="31" r="6.5" fill="#00776d"/>',
        '<text x="593" y="37">10 examples</text>',
        '<text x="26" y="79">Seed</text><text x="814" y="79" text-anchor="middle">Change</text>',
    ]

    def xpos(score):
        if not 0.35 <= score <= 0.60:
            raise ValueError(f"Score {score} outside the shipping chart scale. Review the axis bounds.")
        return 108 + (score - 0.35) * 2440

    for i in range(6):
        value = 0.35 + i * 0.05
        x = xpos(value)
        svg.extend(
            [
                f'<path d="M{x:.1f} 92V{height - 49}" stroke="#d2dce9"/>',
                f'<text class="value" x="{x:.1f}" y="79" text-anchor="middle">{value:.2f}</text>',
            ]
        )
    for i, row in enumerate(rows):
        y = 110 + i * 32
        a, b = xpos(row["before"]), xpos(row["after"])
        svg.extend(
            [
                f'<text x="42" y="{y + 5}" class="value">{row["seed"]}</text>',
                f'<path d="M{a:.1f} {y}H{b:.1f}" stroke="#7f96ab" stroke-width="3"/>',
                f'<circle cx="{a:.1f}" cy="{y}" r="6" stroke="#4a5a73" stroke-width="2.5" fill="#fff"/>',
                f'<circle cx="{b:.1f}" cy="{y}" r="6.5" fill="#00776d"/>',
                f'<text x="814" y="{y + 5}" text-anchor="middle" class="value">{row["delta"]:+.4f}</text>',
            ]
        )
    svg.extend(
        [
            f'<text x="26" y="{height - 19}">Mean metric calls per run: '
            f"{data['before']['mean_evals']:g} for batch 3 and {data['after']['mean_evals']:g} for batch 10.</text>",
            "</svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the committed chart is stale")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("shipping.svg")
    data = render(compare(load("heldout_upstream"), load("heldout_best")))
    current = target.exists() and target.read_text(encoding="utf-8") == data
    if not current and not args.check:
        target.write_text(data, encoding="utf-8", newline="\n")
    ok = current or not args.check
    message = (
        "shipping.svg matches the saved runs" if ok else "Run python research/plot_shipping.py to update shipping.svg"
    )
    print(json.dumps({"ok": ok, "message": message}) if args.json else message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
