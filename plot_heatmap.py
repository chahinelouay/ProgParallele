import numpy as np
import matplotlib.pyplot as plt
import glob

def load_field():
    files = sorted(glob.glob("subdomain_*.csv"))
    if not files:
        raise RuntimeError("No subdomain_*.csv files found")

    rows = []
    for fn in files:
        with open(fn, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != 3:
                    continue
                i = int(parts[0])
                j = int(parts[1])
                T = float(parts[2])
                rows.append((i, j, T))

    if not rows:
        raise RuntimeError("No data read from CSV files")

    max_i = max(r[0] for r in rows)
    max_j = max(r[1] for r in rows)
    Nx = max_i + 1
    Ny = max_j + 1

    field = np.zeros((Nx, Ny), dtype=float)
    for i, j, T in rows:
        field[i, j] = T

    return field

def main():
    field = load_field()
    plt.figure(figsize=(6, 5))
    plt.imshow(field, origin="lower", cmap="hot", aspect="equal")
    plt.colorbar(label="Temperature")
    plt.title("Heatmap of Final Temperature Field (MPI Solver)")
    plt.xlabel("Y index")
    plt.ylabel("X index")
    plt.tight_layout()
    plt.savefig("heatmap.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
