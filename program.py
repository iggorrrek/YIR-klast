import csv
import numpy as np
import matplotlib.pyplot as plt


def load_points(path, x_index=1, y_index=2, skip_value=-1):
    points = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) <= max(x_index, y_index):
                continue
            try:
                x = float(row[x_index])
                y = float(row[y_index])
            except ValueError:
                continue
            if x == skip_value or y == skip_value:
                continue
            points.append((x, y))
    return points


def ring_clustering(points, inner_fraction=0.75):

    X = np.array(points, dtype=float)
    center = X.mean(axis=0)                    
    dist = np.linalg.norm(X - center, axis=1)
    R1 = np.quantile(dist, inner_fraction)
    R2 = dist.max()
    labels = np.where(dist <= R1, 0, 1)

    return labels, center, R1, R2


def plot_rings(points, labels, center, R1, R2):
    X = np.array(points, dtype=float)
    plt.figure(figsize=(8, 8))

    mask0 = labels == 0
    mask1 = labels == 1
    plt.scatter(X[mask0, 0], X[mask0, 1], s=18, alpha=0.7,
                c="tab:blue", label=f"cluster 0 (внутри R1, {mask0.sum()} точек)")
    plt.scatter(X[mask1, 0], X[mask1, 1], s=18, alpha=0.7,
                c="tab:orange", label=f"cluster 1 (кольцо, {mask1.sum()} точек)")

    plt.scatter(center[0], center[1], c="red", marker="X", s=150,
                label="центр (среднее)")
    
    theta = np.linspace(0, 2 * np.pi, 400)
    for R, style, name in [(R1, "--", f"R1={R1:.2f} (75%)"),
                           (R2, "-",  f"R2={R2:.2f} (max)")]:
        plt.plot(center[0] + R * np.cos(theta),
                 center[1] + R * np.sin(theta),
                 linestyle=style, linewidth=1.5, color="black")
        plt.text(center[0] + R, center[1], name, fontsize=9)
    plt.xlabel("x0")
    plt.ylabel("y0")
    plt.title("Кластеризация концентрическими окружностями")
    plt.legend(loc="upper right", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def main():

    points = load_points("test.csv")
    print(f"Загружено точек: {len(points)}")
    labels, center, R1, R2 = ring_clustering(points, inner_fraction=0.75)
    print(f"Центр: ({center[0]:.3f}, {center[1]:.3f})")
    print(f"R1 = {R1:.3f} — внутри {np.sum(labels == 0)} точек "
          f"({100 * np.mean(labels == 0):.1f}%)")
    print(f"R2 = {R2:.3f} — всего {np.sum(labels == 1)} точек вне R1 "
          f"({100 * np.mean(labels == 1):.1f}%)")
    plot_rings(points, labels, center, R1, R2)


if __name__ == "__main__":
    main()