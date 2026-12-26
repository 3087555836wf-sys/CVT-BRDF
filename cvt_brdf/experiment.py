"""CVT-only reconstruction and channel experiment. No training is performed here."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .channel import LEVELS, SEEDS, angles, calibrate, transmit
from .codec import EXPECTED, load_model, read_binary, sha, write_binary
from .data import CONFIG, materials
from .metrics import errors, full


def save_csv(path, rows):
    with Path(path).open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def read_code(path, d):
    if path.stat().st_size != 4 * d:
        raise ValueError("Expected exactly four bytes per component")
    code = np.fromfile(path, dtype="<f4")
    if code.size != d or not np.isfinite(code).all():
        raise ValueError("Malformed material code")
    return code


@torch.inference_mode()
def run(args):
    net = load_model(args.weights, args.d, args.device, local=args.local)
    model_hash = sha(args.weights)

    def encode(x):
        z = net.encode(x[None].to(args.device)).cpu().numpy().reshape(-1).astype("<f4")
        if z.shape != (args.d,) or not np.isfinite(z).all():
            raise ValueError("Nonfinite or malformed encoder output")
        return z

    def decode(code):
        return net.decode(torch.from_numpy(code[None]).to(args.device))[0].cpu().numpy()

    if args.action == "encode":
        encode(read_binary(args.input)).tofile(args.output)
        return
    if args.action == "decode":
        write_binary(
            args.output, torch.from_numpy(decode(read_code(args.input, args.d)))
        )
        return
    names = []
    codes = {}
    for name, gt in materials(args.input):
        names.append(name)
        codes[name] = encode(gt)
    output = Path(args.output)
    output.mkdir(exist_ok=False, parents=True)
    with (output / "run.json").open("x") as meta:
        json.dump(
            dict(
                checkpoint_sha256=model_hash,
                d=args.d,
                device=args.device,
                experiment=args.action,
                kind=getattr(args, "kind", None),
                reference_identity=model_hash == EXPECTED[args.d],
                torch_version=str(torch.__version__),
                numpy_version=np.__version__,
                inputs_sha256=sha(CONFIG / "materials.csv"),
            ),
            meta,
            indent=2,
        )
    save_csv(
        output / "codes.csv",
        [
            dict(material=n, sha256=hashlib.sha256(z.tobytes()).hexdigest())
            for n, z in codes.items()
        ],
    )
    if args.action == "interference":
        # The paired angle and noise streams are material-dependent, not run-order-dependent.
        cal = calibrate(codes, json.loads((CONFIG / "calibration.json").read_text()))
        np.savez(
            output / "calibration.npz",
            center=cal[0],
            scale=cal[1],
            c=cal[2],
            K=(args.d + 1) // 2,
        )
        torch.set_num_threads(2)
        torch.backends.cudnn.allow_tf32 = True
        # Raw file updates and the artificial channel input are different objects.
        # Do not normalize each individual packet.
    records = []
    for name, x in materials(args.input):
        gt = x.numpy()
        if args.action == "quality":
            y = decode(codes[name])
            if args.export:
                write_binary(output / (name + ".binary"), torch.from_numpy(y))
            records.append(
                dict(material=name, checkpoint_sha256=model_hash, **full(y, gt))
            )
            continue
        gt = gt.reshape(3, -1)
        index = angles(name, gt)
        conditions = [("background", None)] + [(args.kind, db) for db in LEVELS]
        for seed in SEEDS:
            for kind, db in conditions:
                z, mask = transmit(codes[name], cal, name, seed, kind, db)
                row = dict(
                    received_code_sha256=hashlib.sha256(z.tobytes()).hexdigest(),
                    gt_index_sha256=hashlib.sha256(
                        index.astype("<i8").tobytes()
                    ).hexdigest(),
                    material=name,
                    seed=seed,
                    kind=kind,
                    jsr=db,
                    impulses="" if mask is None else int(mask.sum()),
                    checkpoint_sha256=model_hash,
                )
                pred = decode(z).reshape(3, -1)[:, index].T.astype(float)
                ref = gt[:, index].T.astype(float)
                if np.isfinite(pred).all() and (pred >= 0).all():
                    row.update(status="SUCCESS", **errors(pred, ref))
                else:
                    row.update(status="INVALID_OUTPUT")
                records.append(row)
    save_csv(output / "records.csv", records)
    if args.action == "quality":
        print(
            {
                k: np.mean([r[k] for r in records]).item()
                for k in ("RMS_LogE", "MAE", "MSE", "RMSE")
            }
        )
    else:
        from .report import summarize

        save_csv(output / "summary.csv", summarize(records, args.kind, names))
