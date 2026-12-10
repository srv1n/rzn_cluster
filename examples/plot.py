"""Draws map.tsv coloured by labels.tsv: python3 plot.py out_dir (needs matplotlib)."""
import csv, sys
import matplotlib.pyplot as plt

d = sys.argv[1]
xy = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(open(f"{d}/map.tsv"), delimiter="\t")]
lab = [r["label"] for r in csv.DictReader(open(f"{d}/labels.tsv"), delimiter="\t")]
ids = {l: i for i, l in enumerate(sorted(set(lab) - {"noise", "excluded"}, key=int))}
colour = [ids.get(l, -1) for l in lab]
plt.figure(figsize=(8, 8))
plt.scatter([p[0] for p in xy], [p[1] for p in xy], c=colour, cmap="tab20", s=2)
plt.axis("equal"); plt.savefig(f"{d}/map.png", dpi=150)
print(f"wrote {d}/map.png")
