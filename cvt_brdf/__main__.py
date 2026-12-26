"""Command-line interface for the full model."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(prog="python -m cvt_brdf")
    commands = p.add_subparsers(dest="action", required=True)
    for op in ["train", "encode", "decode", "quality", "interference"]:
        sub = commands.add_parser(op)
        sub.add_argument("input", type=Path)
        sub.add_argument("output", type=Path)
        sub.add_argument("--d", choices=(7,), type=int, default=7)
        sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if op != "train":
            sub.add_argument("--weights", type=Path, required=True)
            sub.add_argument(
                "--local",
                action="store_true",
                help="Use your own trusted state dict (not a paper result)",
            )
        if op == "interference":
            sub.add_argument("--kind", choices=["gaussian", "bg"], required=True)
        if op == "quality":
            sub.add_argument("--export", action="store_true")
    for op, fields in [
        ("render", ["exe", "template", "binary", "output"]),
        ("images", ["gt", "prediction"]),
        ("compare", ["reference", "prediction"]),
        ("cost", ["package", "code"]),
    ]:
        sub = commands.add_parser(op)
        for field in fields:
            sub.add_argument(field, type=Path)
    a = p.parse_args()
    if a.action == "train":
        from .train import train

        train(a.input, a.d, a.output, a.device)
    elif a.action == "render":
        from .render import render

        render(a.exe, a.template, a.binary, a.output)
    elif a.action == "images":
        from .render import exr, image_metrics

        print(json.dumps(image_metrics(exr(a.gt), exr(a.prediction))))
    elif a.action == "compare":
        from .codec import read_binary
        from .metrics import full

        print(
            json.dumps(
                full(
                    read_binary(a.prediction).numpy(), read_binary(a.reference).numpy()
                )
            )
        )
    elif a.action == "cost":
        from .deployment import cost

        print(json.dumps(cost(a.package, a.code)))
    else:
        from .experiment import run

        if a.output.exists():
            p.error("Use a new destination")
        run(a)


if __name__ == "__main__":
    main()
