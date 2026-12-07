"""Convert a checkpoint fine-tuned with ink-swarm `train.py --arch official` into the layout expected by
`vesuvius.ink_detection.inference.infer` (villa).

Why: argus-v3.pth / reader-v3.pth store every weight twice, under its real name and under an
`.all_modules.` alias of the same parameter (508 keys). train.py keeps only the 264 real ones.
Putting them under `state_dict` (as often done) makes infer load with `missing_keys=244`: part of the
network then runs with uninitialised weights, silently. This script copies the reference checkpoint
and replaces both the real keys and their aliases, so infer reports `missing_keys=0`.

Example:
  python convert_inkswarm_checkpoint.py argus-v3.pth runs/my_ft/last.pt my_ft_infer.pth
"""
import sys

import torch


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    ref_path, ft_path, out_path = sys.argv[1:4]
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    ft = torch.load(ft_path, map_location="cpu", weights_only=False)
    ft = ft["model"] if isinstance(ft, dict) and "model" in ft else ft
    sd = dict(ref["model"])
    real = [k for k in sd if ".all_modules." not in k]
    alias = [k for k in sd if ".all_modules." in k]
    missing = [k for k in real if k not in ft]
    if missing:
        raise SystemExit(f"{len(missing)} weights missing from the fine-tune, e.g. {missing[:3]}")
    link = {}
    for a in alias:                       # P.all_modules.N.param <-> P.<N-th submodule of P>.param
        pre, rest = a.split(".all_modules.", 1)
        n, param = rest.split(".", 1)
        subs = []
        for k in real:
            if k.startswith(pre + "."):
                nm = k[len(pre) + 1:].split(".")[0]
                if nm not in subs:
                    subs.append(nm)
        k = f"{pre}.{subs[int(n)]}.{param}" if int(n) < len(subs) else None
        if k not in sd or tuple(sd[k].shape) != tuple(sd[a].shape) or not torch.equal(sd[k], sd[a]):
            raise SystemExit(f"cannot resolve alias {a} -> {k}")
        link[a] = k
    for k in real:
        sd[k] = ft[k].to(sd[k].dtype)
    for a, k in link.items():
        sd[a] = sd[k]
    out = dict(ref); out["model"] = sd; out.pop("state_dict", None)
    torch.save(out, out_path)
    print(f"ok: {len(real)} weights + {len(link)} aliases -> {out_path}")


if __name__ == "__main__":
    main()
