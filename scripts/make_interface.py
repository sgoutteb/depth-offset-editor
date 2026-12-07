"""Create the interactive offset editor (index.html) in a folder that already contains img/ (and optionally img_ct/).

Example:
  python make_interface.py editor/ --name "PHerc0846B seed_3170 fwd" --kmin -15 --kmax 15 --file offsets_seed_3170_fwd.json

Open editor/index.html in a browser (no server needed). Left click: k+1, right click: k-1, middle click: k=0.
"Save" downloads the offsets JSON used by apply_offsets.py.
"""
import argparse
import re
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "interface" / "template.html"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--name", required=True, help="label shown in the page and stored in the JSON")
    ap.add_argument("--kmin", type=int, default=-15)
    ap.add_argument("--kmax", type=int, default=15)
    ap.add_argument("--file", default="offsets.json", help="name of the downloaded JSON")
    ap.add_argument("--reference", default="k relative to the rendered surface")
    a = ap.parse_args()
    folder = Path(a.folder)
    if not (folder / "img").is_dir():
        raise SystemExit(f"{folder}/img not found: run export_previews.py first")
    key = "offsets_" + re.sub(r"[^A-Za-z0-9_]+", "_", a.name)
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("__NAME__", a.name).replace("__KMIN__", str(a.kmin)).replace("__KMAX__", str(a.kmax))
            .replace("__KEY__", key).replace("__FILE__", a.file).replace("__REF__", a.reference.replace('"', "'")))
    (folder / "index.html").write_text(html, encoding="utf-8")
    print("interface ->", folder / "index.html")


if __name__ == "__main__":
    main()
