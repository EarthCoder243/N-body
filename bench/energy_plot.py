'''
Energy drift vs steps from bench/results/energy.csv 
'''
import csv, os
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

def loadRuns(path):
    groups = {}
    for row in csv.reader(open(path)):
        if not row or row[0] == "label":
            continue
        name = row[0].rsplit("-s", 1)[0]
        groups.setdefault(name, []).append((int(row[3]), float(row[-1])))
    return groups

def main():
    groups = loadRuns(os.path.join(RES, "energy.csv"))
    plt.figure(figsize=(6, 4))
    for name, points in sorted(groups.items()):
        points.sort()
        plt.loglog([p[0] for p in points], [abs(p[1]) for p in points], "o-", label=name)
        print(name, " ".join(f"{s}:{d:+.2e}" for s, d in points))
    plt.xlabel("Steps")
    plt.ylabel("|Relative Energy Drift|")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RES, "energy_drift.png"), dpi=150)

if __name__ == "__main__":
    main()