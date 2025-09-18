import numpy as np
import matplotlib.pyplot as plt
import os
import csv

# ---- CONFIG ----
WIDTH, HEIGHT = 350, 220
FRAMES = 30
ITER_MAX = 65
ZOOM_START, ZOOM_END = 1.0, 12.0
CENTER_X, CENTER_Y = -0.8, 0.0
OUTPUT_DIR = "output_py"
CSV_LOG = "fractal_stats.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def fire_palette(idx, maxval):
    t = np.sqrt(idx / maxval)
    r = int(255 * t)
    g = int(70 + 185 * t)
    b = int(90 + 140 * (1-t))
    return (r, g, b)

def entropy(hist):
    total = np.sum(hist)
    return -np.sum((x/total)*np.log2(x/total) for x in hist if x > 0)

stats_rows = [("frame", "mean_iter", "entropy")]

for frame in range(FRAMES):
    zoom = ZOOM_START * ((ZOOM_END/ZOOM_START) ** (frame/(FRAMES-1)))
    scale = 1.5 / zoom
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    fractal = np.zeros((HEIGHT, WIDTH))
    iters = []
    hist = np.zeros(ITER_MAX+2)
    for y in range(HEIGHT):
        im = CENTER_Y + scale * (y - HEIGHT / 2) / HEIGHT
        for x in range(WIDTH):
            re = CENTER_X + scale * (x - WIDTH / 2) / WIDTH
            c = complex(re, im)
            z = 0
            n = 0
            while abs(z) < 2 and n < ITER_MAX:
                z = z*z + c
                n += 1
            fractal[y, x] = n
            iters.append(n)
            hist[n] += 1
            img[y, x] = (0,0,0) if n == ITER_MAX else fire_palette(n, ITER_MAX)
    mean_iter = float(np.mean(iters))
    ent = entropy(hist)
    stats_rows.append((frame, round(mean_iter,3), round(ent,3)))
    plt.imsave(f"{OUTPUT_DIR}/frame{frame:03d}.png", img)
    print(f"Frame {frame+1}/{FRAMES} -- mean_iter={mean_iter:.3f}, entropy={ent:.3f}")

with open(os.path.join(OUTPUT_DIR, CSV_LOG), "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(stats_rows)

print(f"All PNGs saved in '{OUTPUT_DIR}'. Frame stats in '{OUTPUT_DIR}/{CSV_LOG}'.")
