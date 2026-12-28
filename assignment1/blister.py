"""Task 1: synthetic strip set, approach B (enhancement aid) and C (rule-based)."""
import cv2, numpy as np, csv, time, os

SCALE = 10                                   # pixels per mm
W, H = 90 * SCALE, 60 * SCALE                # strip 90 x 60 mm
CENTRES = [(90 + 180*c, 170 + 260*r) for r in range(2) for c in range(5)]
R = 40                                       # tablet radius = 4 mm
PINK = (180, 170, 235)                       # batch colour (BGR)

def make_strip(kind, rng):
    img = np.full((H, W, 3), 135, np.uint8)  # foil background
    bad = int(rng.integers(10))
    for i, (x, y) in enumerate(CENTRES):
        if i == bad and kind == "missing": continue
        col = (120, 220, 235) if (i == bad and kind == "colour") else PINK
        cv2.circle(img, (x, y), R, col, -1)
        if i == bad and kind == "broken":
            cv2.ellipse(img, (x, y), (R+1, R+1), 0, 20, 100, (135,135,135), -1)
    px, py = int(rng.integers(120, 780)), int(rng.integers(285, 315))
    if kind == "pinhole": cv2.circle(img, (px, py), 3, (20,20,20), -1)
    if kind == "smudge":  cv2.ellipse(img, (px, py), (35,12), 15, 0, 360, (60,60,60), -1)
    if kind == "unseen_hair":                # defect with no rule written for it
        x, y = CENTRES[bad]
        cv2.line(img, (x-25, y-10), (x+25, y+12), (150,140,200), 2)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)

def enhance(img):                            # approach B
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return cv2.resize(g, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

def inspect(img):                            # approach C
    blur = cv2.medianBlur(img, 3)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(float)
    ref = cv2.cvtColor(np.uint8([[PINK]]), cv2.COLOR_BGR2LAB)[0,0].astype(float)
    reasons = []
    background = np.full((H, W), 255, np.uint8)
    for x, y in CENTRES:
        m = np.zeros((H, W), np.uint8); cv2.circle(m, (x, y), R-3, 255, -1)
        px = lab[m > 0]
        tablet = np.linalg.norm(px[:,1:] - ref[1:], axis=1) < 15
        if tablet.mean() < 0.95:
            chroma = np.hypot(*(np.median(px[:,1:], axis=0) - 128))
            if chroma < 8: reasons.append("missing")
            elif np.linalg.norm(np.median(px[:,1:], axis=0) - ref[1:]) > 15: reasons.append("colour")
            else: reasons.append("broken")
        cv2.circle(background, (x, y), R+4, 0, -1)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    dark = ((gray < 100) & (background > 0)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    for a in stats[1:, cv2.CC_STAT_AREA]:
        if a >= 8: reasons.append("pinhole" if a < 100 else "smudge")
    return reasons

if __name__ == "__main__":
    rng = np.random.default_rng(54)
    kinds = (["good"]*10 + ["missing"]*5 + ["broken"]*5 + ["colour"]*5 +
             ["pinhole"]*5 + ["smudge"]*5 + ["unseen_hair"]*5)
    os.makedirs("strips", exist_ok=True)
    rows = []
    for i, k in enumerate(kinds, 1):
        img = make_strip(k, rng)
        cv2.imwrite(f"strips/strip_{i:02d}.png", img)
        t = time.perf_counter(); enhance(img); tb = (time.perf_counter()-t)*1000
        t = time.perf_counter(); r = inspect(img); tc = (time.perf_counter()-t)*1000
        rows.append([i, k, "reject" if r else "accept", "+".join(r) or "-", round(tb,2), round(tc,2)])
    with open("decisions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strip","truth","C_decision","C_reason","B_ms","C_ms"]); w.writerows(rows)
    for r in rows: print(r)
    print("mean ms B", np.mean([r[4] for r in rows]), "C", np.mean([r[5] for r in rows]))
    ex = [cv2.imread(f"strips/strip_{i:02d}.png") for i in (1,11,16,21,26,31)]
    cv2.imwrite("samples.png", np.vstack([np.hstack(ex[:3]), np.full((10,2700,3),255,np.uint8), np.hstack(ex[3:])]))
