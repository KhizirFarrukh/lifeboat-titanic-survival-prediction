"""Command line: `lifeboat train` and `lifeboat predict`."""

import argparse
import math

import joblib
import pandas as pd

from lifeboat import data, train
from lifeboat.explain import explain

TITLES = ["Mr", "Mrs", "Miss", "Master", "Rare"]


def guess_title(sex: str, age: float | None) -> str:
    child = age is not None and age < 13
    if sex == "male":
        return "Master" if child else "Mr"
    return "Miss" if age is not None and age < 18 else "Mrs"


def passenger(args: argparse.Namespace) -> pd.DataFrame:
    """Build a one-row table with the same columns the model was trained on."""
    title = args.title or guess_title(args.sex, args.age)
    party = args.party_size or args.siblings_spouses + args.parents_children + 1
    return pd.DataFrame(
        [
            {
                "pclass": float(args.pclass), "name": f"Passenger, {title}. Example",
                "sex": args.sex, "age": math.nan if args.age is None else args.age,
                "sibsp": float(args.siblings_spouses), "parch": float(args.parents_children),
                "fare": math.nan if args.fare is None else args.fare,
                "cabin": args.cabin, "embarked": args.embarked, "party_size": float(party),
            }
        ]
    )[data.INPUT_COLUMNS]  # fmt: skip


def show(value) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def predict(args: argparse.Namespace) -> None:
    if not train.MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run `lifeboat train` first.")
    saved = joblib.load(train.MODEL_PATH)
    row = passenger(args)
    probability = saved["pipeline"].predict_proba(row)[0, 1]
    result = explain(saved["pipeline"], saved["background"], row)

    print(f"Survival probability: {probability:.0%}  (model: {saved['name']})")
    if args.title is None:
        print(f"Title assumed: {result.values['title'].iloc[0]} (set it with --title)")
    print(f"\nWhat moved the prediction ({result.unit}):")
    effects = result.contributions.iloc[0]
    for name in effects.abs().sort_values(ascending=False).index[: args.top]:
        direction = "raises" if effects[name] > 0 else "lowers"
        value = show(result.values[name].iloc[0])
        print(f"  {name:16s} = {value:10s} {direction} it  {effects[name]:+.2f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lifeboat", description="Titanic survival prediction")
    commands = parser.add_subparsers(dest="command", required=True)

    t = commands.add_parser("train", help="download data, compare models, save the best one")
    t.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda when available")

    p = commands.add_parser("predict", help="score one passenger and explain the result")
    p.add_argument("--sex", choices=["female", "male"], required=True)
    p.add_argument("--pclass", type=int, choices=[1, 2, 3], required=True, help="ticket class")
    p.add_argument("--age", type=float, help="filled with a typical age if left out")
    p.add_argument("--fare", type=float, help="ticket price in pounds, for the whole ticket")
    p.add_argument("--siblings-spouses", type=int, default=0)
    p.add_argument("--parents-children", type=int, default=0)
    p.add_argument("--party-size", type=int, help="people on the ticket (default: family size)")
    p.add_argument("--cabin", help="for example C85")
    p.add_argument("--embarked", choices=["C", "Q", "S"], default="S")
    p.add_argument("--title", choices=TITLES)
    p.add_argument("--top", type=int, default=6, help="number of reasons to show")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        train.run(args.device)
    else:
        predict(args)


if __name__ == "__main__":
    main()
