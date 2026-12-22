"""ITA0515 Assignment 1 - Blister-pack inspection experiments (SYNTHETIC images).
Run:  pip install opencv-python numpy matplotlib ; python cv_assignment.py
Outputs: figures (*.png) and results.json in the current folder."""
import cv2, numpy as np, json, time, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

cv2.setRNGSeed(1); rng = np.random.default_rng(1)
R = {}
MMPP = 0.075                                   # 120 mm / 1600 px
W, H, TR = 1600, 1200, 53                      # image size, tablet radius (px)
COL = {"white": (225, 228, 230), "yellow": (60, 205, 232), "pink": (165, 140, 232)}  # BGR
CLASSES = ["ok", "missing", "broken", "wrong"]
CENTRES = [(800 + (i - 2) * 220, 600 + (j - .5) * 300) for j in range(2) for i in range(5)]

# ---------------- synthetic strip generator ----------------
# Draw one blister strip: belt, foil, 10 cavities, one injected defect, glare and noise
def make_strip(cls="ok", colour="white", gain=None, glare=True, noise=2.5):
    img = np.full((H, W, 3), 45, np.uint8)                        # belt
    dx, dy = rng.integers(-13, 14, 2)                             # +/-1 mm position
    cv2.rectangle(img, (200 + dx, 200 + dy), (1400 + dx, 1000 + dy), (135, 135, 138), -1)  # foil
    bad = int(rng.integers(10))
    for k, (x, y) in enumerate(CENTRES):
        c = (int(x + dx), int(y + dy))
        col = np.array(COL[colour])
        state = cls if k == bad else "ok"
        cv2.circle(img, c, TR + 14, (112, 112, 115), -1)          # blister cavity
        if state == "missing":
            continue
        if state == "wrong":
            col = np.array(COL[[n for n in COL if n != colour][rng.integers(2)]])
        cv2.circle(img, c, TR, col.tolist(), -1, cv2.LINE_AA)
        if state == "broken":                                     # bite out of the edge
            a = rng.uniform(0, 2 * np.pi); br = int(rng.integers(12, 32))
            p = (int(c[0] + TR * np.cos(a)), int(c[1] + TR * np.sin(a)))
            cv2.circle(img, p, br, (112, 112, 115), -1, cv2.LINE_AA)
    f = img.astype(np.float32)
    if glare:                                                     # specular spots
        yy, xx = np.mgrid[0:H, 0:W]
        for _ in range(3):
            gx, gy = rng.uniform(250, 1350), rng.uniform(250, 950)
            f += (rng.uniform(40, 110) * np.exp(-((xx - gx)**2 + (yy - gy)**2) / (2 * 35**2)))[..., None]
    g = rng.uniform(.85, 1.1) if gain is None else gain
    f = f * g + rng.normal(0, noise, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), (dx, dy), bad

# Balanced labelled set: n_per strips of every class
def dataset(n_per, **kw):
    out = []
    for i in range(n_per):
        for cls in CLASSES:
            colour = list(COL)[i % 3]
            img, off, _ = make_strip(cls, colour, **kw)
            out.append((img, cls, colour, off))
    return out

# ---------------- features and three pipeline depths ----------------
# LOW level: pixels only (grey, blur, threshold), then count the dark pixels
def low_feature(img):                        # A: count of dark pixels in the strip
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, b = cv2.threshold(g[200:1000, 200:1400], 140, 255, cv2.THRESH_BINARY_INV)
    return cv2.countNonZero(b)

# Find the strip outline to correct its +/-1 mm position shift
def locate(img):                             # registration: strip offset (mid-level)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 80, 255, cv2.THRESH_BINARY)
    cnt = max(cv2.findContours(b, 0, 2)[0], key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    return x + w // 2 - 800, y + h // 2 - 600

# MID level: segment each cavity and measure area, circularity, solidity, colour
def cell_features(img, colour):              # mid-level: one vector per cavity
    dx, dy = locate(img); feats = []
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = cv2.cvtColor(np.uint8([[COL[colour]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    for x, y in CENTRES:
        x, y = int(x + dx), int(y + dy); r = TR + 8
        p = lab[y - r:y + r, x - r:x + r]
        chroma = np.hypot(p[..., 1] - 128, p[..., 2] - 128)
        mask = (((p[..., 0] > 165) | (chroma > 22)) * 255).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs = cv2.findContours(mask, 0, 2)[0]
        if not cs:
            feats.append([0, 0, 0, 1.0, 0]); continue
        c = max(cs, key=cv2.contourArea); area = cv2.contourArea(c)
        per = cv2.arcLength(c, True) + 1e-6
        hull = cv2.contourArea(cv2.convexHull(c)) + 1e-6
        inside = np.zeros(mask.shape, np.uint8); cv2.drawContours(inside, [c], -1, 255, -1)
        m = cv2.mean(p, inside)
        de = np.hypot(m[1] - ref[1], m[2] - ref[2]) / 60      # chroma difference
        feats.append([area / (np.pi * TR**2), 4 * np.pi * area / per**2, area / hull,
                      min(de, 1.5), m[0] / 255])
    return np.array(feats, np.float32)

# HIGH level (rules): missing first, then wrong colour, then broken
def rule(feats):                             # B: hand-written rules
    if (feats[:, 0] < .35).any(): return "missing"
    if (feats[:, 3] > .25).any(): return "wrong"
    if ((feats[:, 0] < .93) | (feats[:, 2] < .955)).any(): return "broken"
    return "ok"

print("Generating data ...")
train = dataset(25); test = dataset(50)
# A: threshold learned from training data
tr_cnt = np.array([low_feature(d[0]) for d in train]); tr_y = np.array([d[1] != "ok" for d in train])
cands = np.percentile(tr_cnt, np.arange(0, 101))
T = float(max(cands, key=lambda t: ((tr_cnt > t) == tr_y).mean()))
# C: KNN on per-cavity features; training labels = which cavity was altered
X, y = [], []
for img, cls, colour, _ in train:
    f = cell_features(img, colour)
    if cls == "ok":
        X += list(f); y += [0] * 10
    else:
        k = int(np.argmax(np.abs(f[:, 0] - 1) + np.abs(f[:, 2] - 1) + f[:, 3]))
        X.append(f[k]); y.append(CLASSES.index(cls))
X = np.array(X, np.float32); y = np.array(y, np.int32)
# HIGH level (classifier): k-nearest neighbours trained on cavity features
knn = cv2.ml.KNearest_create(); knn.train(X, cv2.ml.ROW_SAMPLE, y)

def predict_knn(img, colour):
    _, res, nb, _ = knn.findNearest(cell_features(img, colour), 3)
    res = res.ravel().astype(int); bad = res[res > 0]
    if len(bad) == 0: return "ok", float((nb == 0).mean())
    k = int(np.bincount(bad).argmax())
    return CLASSES[k], float((nb[res == k] == k).mean())

# Accuracy, escaped defects, false rejects and time per image
def evaluate(data, fn, binary_only=False):
    t = time.perf_counter(); preds = [fn(d) for d in data]
    ms = (time.perf_counter() - t) / len(data) * 1000
    truth = [d[1] for d in data]
    det = np.mean([(p == "ok") == (t_ == "ok") for p, t_ in zip(preds, truth)])
    cls = None if binary_only else np.mean([p == t_ for p, t_ in zip(preds, truth)])
    n_def = sum(t_ != "ok" for t_ in truth)
    esc = sum(p == "ok" and t_ != "ok" for p, t_ in zip(preds, truth))
    fr = sum(p != "ok" and t_ == "ok" for p, t_ in zip(preds, truth))
    return dict(ok_reject_acc=round(100 * det, 1), class_acc=None if cls is None else round(100 * cls, 1),
                escaped=int(esc), defective=n_def, false_reject=int(fr), ms=round(ms, 1))

low = lambda d: "defective" if low_feature(d[0]) > T else "ok"
mid = lambda d: rule(cell_features(d[0], d[2]))
high = lambda d: predict_knn(d[0], d[2])[0]
hard = dataset(15, gain=.65) + dataset(15, gain=1.25)
for name, data in (("normal", test), ("hard", hard)):
    R["t2_" + name] = {"low": evaluate(data, low, True), "mid": evaluate(data, mid), "high": evaluate(data, high)}

# ---------------- Task 1: speed, repeatability, sheets for human graders ----------------
a = [mid(d) for d in test[:40]]; b = [mid(d) for d in test[:40]]
R["t1_repeat"] = float(np.mean(np.array(a) == np.array(b)))
idx = rng.permutation(len(test))[:30]; thumbs = []
with open("answer_key.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["image", "truth", "rule_based"])
    for n, i in enumerate(idx, 1):
        img = test[i][0]; w.writerow([n, test[i][1], mid(test[i])])
        t = cv2.resize(img[180:1020, 180:1420], (372, 252), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{n} ({test[i][2]} batch)", (6, 20), 0, .6, (255, 255, 255), 2); thumbs.append(t)
cv2.imwrite("grading_sheet.png", np.vstack([np.hstack(thumbs[i:i + 5]) for i in range(0, 30, 5)]))
g = cv2.cvtColor(test[1][0], cv2.COLOR_BGR2GRAY)
cv2.imwrite("enhance.png", cv2.resize(np.hstack([g, cv2.equalizeHist(g)]), None, fx=.3, fy=.3))
show = [make_strip(c, "yellow")[0] for c in CLASSES]
for im, c in zip(show, CLASSES): cv2.putText(im, c, (40, 100), 0, 3, (255, 255, 255), 6)
cv2.imwrite("samples.png", cv2.resize(np.vstack([np.hstack(show[:2]), np.hstack(show[2:])]), None, fx=.3, fy=.3))

# ---------------- Task 3: colour spaces ----------------
# Task 3: tablet patches at a chosen lighting level (gain)
def tablets(gain, n=30):
    out = []
    for i in range(n):
        name = list(COL)[i % 3]
        p = np.array(COL[name], float) + rng.normal(0, 6, 3)
        p = np.clip(p * gain * rng.uniform(.93, 1.07) + rng.normal(0, 3, (60, 60, 3)), 0, 255).astype(np.uint8)
        out.append((p, name))
    return out
def colfeat(p, space):
    if space == "BGR": return p.reshape(-1, 3).mean(0)
    if space == "HSV":
        h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
        ang = h[:, 0] * np.pi / 90; s = h[:, 1].mean()      # circular hue x saturation
        return np.array([s * np.cos(ang).mean(), s * np.sin(ang).mean()])
    return cv2.cvtColor(p, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0)[1:]
ref, t1, t2, half = tablets(1.0), tablets(1.0), tablets(.75), tablets(.5)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
R["t3"] = {}
for k, sp in enumerate(["BGR", "HSV", "LAB"]):
    cen = {n: np.mean([colfeat(p, sp) for p, m in ref if m == n], 0) for n in COL}
    acc = lambda s: round(100 * np.mean([min(cen, key=lambda n: np.linalg.norm(colfeat(p, sp) - cen[n])) == m for p, m in s]), 1)
    t = time.perf_counter()
    for _ in range(10): [colfeat(p, sp) for p, _n in t1]
    R["t3"][sp] = dict(same=acc(t1), dim75=acc(t2), dim50=acc(half), ms=round((time.perf_counter() - t) / 300 * 1000, 3))
    for p, m in t1 + t2:
        f = colfeat(p, sp); xy = (f[2], f[1]) if sp == "BGR" else (f[0], f[1])
        ax[k].scatter(*xy, c={"white": "gray", "yellow": "orange", "pink": "deeppink"}[m], s=14)
    ax[k].set_title({"BGR": "BGR (R vs G)", "HSV": "HSV (S·cosH vs S·sinH)", "LAB": "Lab (a* vs b*)"}[sp])
plt.tight_layout(); plt.savefig("colour.png", dpi=140); plt.close()
a8, b8 = np.full((1, 1), 250, np.uint8), np.full((1, 1), 10, np.uint8)
R["overflow"] = [int(cv2.add(a8, b8)[0, 0]), int((a8 + b8)[0, 0])]
R["swap"] = {n: [int(cv2.cvtColor(np.uint8([[c]]), m)[0, 0, 0]) for m in (cv2.COLOR_BGR2HSV, cv2.COLOR_RGB2HSV)] for n, c in COL.items()}

# ---------------- Task 4: connectivity ----------------
# Task 4: m-connectivity - use a diagonal link only if no shared 4-neighbour exists
def m_label(b):
    h, w = b.shape; lab = np.zeros((h, w), int); n = 0
    on = lambda r, c: 0 <= r < h and 0 <= c < w and b[r, c] > 0
    for r, c in zip(*np.nonzero(b)):
        if lab[r, c]: continue
        n += 1; lab[r, c] = n; st = [(r, c)]
        while st:
            i, j = st.pop()
            nb = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
            for di, dj in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                if not on(i + di, j) and not on(i, j + dj): nb.append((i + di, j + dj))
            for p, q in nb:
                if on(p, q) and not lab[p, q]: lab[p, q] = n; st.append((p, q))
    return n
def count(b):
    return [cv2.connectedComponents(b, connectivity=4)[0] - 1, cv2.connectedComponents(b, connectivity=8)[0] - 1, m_label(b)]
def pat(rows): return (np.array([[int(c) for c in r] for r in rows], np.uint8)) * 255
P = {"Diagonal line": pat(["1000", "0100", "0010", "0001"]),
     "Two blocks at a corner": pat(["1100", "1100", "0011", "0011"]),
     "Checkerboard 3x3": pat(["101", "010", "101"]),
     "Ring (diamond)": pat(["010", "101", "010"]),
     "Double path": pat(["011", "110", "001"])}
R["t4_pat"] = {k: count(v) for k, v in P.items()}
rows = []; outimg = None; tm = np.zeros(3)
for i in range(10):
    cls = ["ok", "missing", "broken"][i % 3]
    img, _, _ = make_strip(cls, "yellow", glare=(i > 5))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b = cv2.inRange(hsv, (10, 70, 80), (45, 255, 255))
    b = cv2.resize(b, (400, 300), interpolation=cv2.INTER_NEAREST)
    truth = 9 if cls == "missing" else 10
    res = []
    for j, fn in enumerate((lambda: cv2.connectedComponentsWithStats(b, connectivity=4)[0] - 1,
                            lambda: cv2.connectedComponentsWithStats(b, connectivity=8)[0] - 1,
                            lambda: m_label(b))):
        t = time.perf_counter(); res.append(fn()); tm[j] += (time.perf_counter() - t) * 100
    rows.append([i + 1, cls, truth] + res)
    if i == 2:
        n, lab = cv2.connectedComponents(b)
        outimg = cv2.applyColorMap((lab * (255 // max(n - 1, 1))).astype(np.uint8), cv2.COLORMAP_JET); outimg[lab == 0] = 0
cv2.imwrite("labels.png", outimg)
R["t4_rows"] = rows; R["t4_ms"] = [round(float(v), 2) for v in tm]

# ---------------- Task 5: blur, skew, line scan ----------------
base = make_strip("broken", "white", gain=1, glare=False, noise=1)[0]
# Task 5: motion blur length = belt speed x exposure time
def motion(img, exp_ms, v=400):
    k = max(1, int(round(v * exp_ms / 1000 / MMPP)))
    return cv2.filter2D(img, -1, np.ones((k, 1)) / k)
# Draw a small dark dot, blur and sample it, then check it is still visible
def dot_test(exp_ms, v=400, size=0.4, mmpp=MMPP, n=200, depth=60):
    """fraction of dark defects of given size still detected after blur+noise"""
    hit = 0
    for _ in range(n):
        s = 8; S = 80                                    # supersampled scene
        big = np.full((S * s, S * s), 200, np.float32)
        d = size / mmpp * s
        cv2.circle(big, (int(S * s / 2 + rng.uniform(0, s)),) * 2, max(1, int(d / 2)), 200 - depth, -1)
        k = max(1, int(round(v * exp_ms / 1000 / mmpp * s)))
        big = cv2.blur(big, (1, k))
        im = cv2.resize(big, (S, S), interpolation=cv2.INTER_AREA) + rng.normal(0, 3, (S, S))
        hit += (200 - cv2.GaussianBlur(im.astype(np.float32), (3, 3), 0)).max() > 20
    return round(100 * hit / n, 1)
R["t5"] = [[e, round(0.4 * e, 3), round(0.4 * e / MMPP, 2), dot_test(e)] for e in (0.1, 1, 4)]
blur = motion(base, 4)
skew = np.zeros_like(base)
for r in range(H):                                      # 16 ms readout -> 6.4 mm skew
    skew[r] = np.roll(base[r], int(400 * 0.016 * r / H / MMPP), axis=0)
def linescan(speed_err):
    idx_ = np.clip((np.arange(H) * (1 + speed_err)).astype(int), 0, H - 1); return base[idx_]
panel = [blur, skew, linescan(0), linescan(.10)]
for im, t in zip(panel, ["A: 4 ms blur", "Rolling-shutter skew", "C: line scan, synced", "C: 10% speed error"]):
    cv2.putText(im, t, (30, 100), 0, 2.6, (0, 255, 255), 6)
cv2.imwrite("sensors.png", cv2.resize(np.vstack([np.hstack(panel[:2]), np.hstack(panel[2:])]), None, fx=.3, fy=.3))

# ---------------- Task 6: sampling ----------------
# Task 6: re-sample a fine master image and measure detection and size error
def samp(mmpp, size=0.4, n=300, interp=cv2.INTER_AREA):
    hit, err = 0, []
    for _ in range(n):
        F = 0.01; S = 1200                              # master: 12 mm patch, 0.01 mm/px
        m = np.full((S, S), 200, np.uint8)
        cx, cy = rng.integers(560, 640, 2)
        cv2.circle(m, (int(cx), int(cy)), int(size / 2 / F), 140, -1)
        n_ = int(round(S * F / mmpp))
        im = cv2.resize(m, (n_, n_), interpolation=interp).astype(float) + rng.normal(0, 4, (n_, n_))
        k = int((im < 170).sum())
        if k >= 4:
            hit += 1; err.append(abs(2 * np.sqrt(k / np.pi) * mmpp - size))
    return round(100 * hit / n, 1), round(float(np.mean(err)), 3) if err else None
R["t6"] = {}
for name, mm, px in [("0.3 MP", 0.1875, (640, 480)), ("2 MP", 0.075, (1600, 1200)), ("6 MP", 0.045, (3000, 2000))]:
    big = cv2.resize(base, px)
    t = time.perf_counter()
    for _ in range(20): cv2.findContours(cv2.threshold(cv2.cvtColor(cv2.GaussianBlur(big, (5, 5), 0), 6), 150, 255, 0)[1], 0, 2)
    ms = (time.perf_counter() - t) / 20 * 1000
    R["t6"][name] = dict(mmpp=mm, px=round(0.4 / mm, 1), area=samp(mm), near=samp(mm, interp=cv2.INTER_NEAREST),
                         mbs=round(px[0] * px[1] * 3 * 13.4 / 1e6, 1), tb=round(px[0] * px[1] * 3 * 4 * 3600 * 8 * 30 / 1e12, 1), ms=round(ms, 1))
tiles = []
for px in [(640, 480), (1600, 1200), (3000, 2000)]:
    s = cv2.resize(base, px, interpolation=cv2.INTER_AREA)
    s = cv2.resize(s, (800, 600), interpolation=cv2.INTER_NEAREST)[150:450, 100:400]
    tiles.append(cv2.resize(s, (400, 400), interpolation=cv2.INTER_NEAREST))
cv2.imwrite("sampling.png", np.hstack(tiles))

# ---------------- Task 7: quantization ----------------
# Task 7: tablet with a faint crack 8-12 grey levels darker
def crack_img(crack):
    im = np.full((106, 106), 90.0); cv2.circle(im, (53, 53), 50, 201, -1)
    if crack:
        a_ = rng.uniform(0, np.pi); d = (int(40 * np.cos(a_)), int(40 * np.sin(a_)))
        cv2.line(im, (53 - d[0], 53 - d[1]), (53 + d[0], 53 + d[1]), 201 - rng.uniform(8, 12), 4)
    return np.clip(im + rng.normal(0, 2, im.shape), 0, 255)
samples = [(crack_img(i % 2), i % 2) for i in range(400)]
mask = np.zeros((106, 106), np.uint8); cv2.circle(mask, (53, 53), 44, 255, -1)
def score(im):
    blur_ = cv2.GaussianBlur(im.astype(np.float32), (5, 5), 0)
    return float(np.median(blur_[mask > 0]) - np.percentile(blur_[mask > 0], 3))
strip_g = cv2.cvtColor(make_strip("ok", "white")[0], cv2.COLOR_BGR2GRAY)
R["t7"] = {}
for bits in (12, 8, 6, 5, 4):
    step = 256 / 2**bits
    q = lambda im: (np.floor(im / step) * step) if bits < 12 else (np.round(im * 16) / 16)
    s = np.array([score(q(im)) for im, _ in samples]); lab_ = np.array([l for _, l in samples])
    th = max(np.linspace(s.min(), s.max(), 200), key=lambda t: ((s[:200] > t) == lab_[:200]).mean())
    acc = ((s[200:] > th) == lab_[200:]).mean()
    miss = ((s[200:] <= th) & (lab_[200:] == 1)).sum() / lab_[200:].sum()
    if bits <= 8:
        kb = len(cv2.imencode(".png", q(strip_g).astype(np.uint8))[1]) / 1024
    else:
        kb = len(cv2.imencode(".png", (strip_g.astype(np.uint16) * 16 + rng.integers(0, 16, strip_g.shape)).astype(np.uint16))[1]) / 1024
    contrast = float(np.mean([abs(q(np.float64(201)) - q(np.float64(201 - d))) for d in range(8, 13)]))
    R["t7"][bits] = dict(contrast=round(contrast, 1), acc=round(100 * float(acc), 1), miss=round(100 * float(miss), 1),
                         kb=round(kb), tb=round(kb * 1024 * 3456000 / 1e12, 2))
ramp = np.tile(np.linspace(150, 230, 400), (80, 1))
cv2.imwrite("quant.png", np.vstack([(np.floor(ramp / s) * s).astype(np.uint8) for s in (1, 4, 8, 16)]))

# ---------------- Task 8: illumination and flat field ----------------
yy, xx = np.mgrid[0:300, 0:400]
illum = 0.55 + 0.45 * np.exp(-((xx - 120)**2 + (yy - 90)**2) / (2 * 170**2))
# Task 8: uneven illumination x reflectance, f = i * r
def spot_scene(defect):
    r = np.full((300, 400), 200.0); pos = None
    if defect:
        pos = (int(rng.integers(20, 380)), int(rng.integers(20, 280))); cv2.circle(r, pos, 4, 165, -1)
    return r * illum + rng.normal(0, 2, r.shape)
white = np.mean([200 * illum + rng.normal(0, 2, illum.shape) for _ in range(20)], 0)
def det_rate(fix):
    hit = fa = 0
    for i in range(200):
        d = i % 2; im = spot_scene(d)
        if fix: im = im / white * 200
        flag = cv2.GaussianBlur(im.astype(np.float32), (5, 5), 0).min() < (180 if fix else float(np.median(im)) - 20)
        hit += flag and d; fa += flag and not d
    return [int(hit), int(fa)]
R["t8"] = dict(nonuni=round(100 * float((illum.max() - illum.min()) / (illum.max() + illum.min())), 1), before=det_rate(False), after=det_rate(True))
fl = spot_scene(1)
cv2.imwrite("flatfield.png", np.hstack([np.clip(illum * 255, 0, 255), np.clip(fl, 0, 255), np.clip(fl / white * 200, 0, 255)]).astype(np.uint8))

# ---------------- Task 9: three front-ends on the same scenes ----------------
# Task 9: imitate the image quality of front-ends A, B and C
def config(img, name):
    if name == "A":                                  # 0.3 MP, 4 ms, ambient flicker, JPEG
        im = motion(img, 4)
        im = np.clip(im * rng.uniform(.75, 1.2), 0, 255).astype(np.uint8)
        im = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
        im = cv2.imdecode(cv2.imencode(".jpg", im, [1, 75])[1], 1)
    elif name == "B":
        im = motion(img, 0.1)
    else:
        im = cv2.resize(motion(img, 0.1), (3000, 2250), interpolation=cv2.INTER_CUBIC)
    return im
R["t9"] = {}
eval_set = dataset(30, glare=True)
for name in "ABC":
    preds, ms = [], 0
    for img, cls, colour, _ in eval_set:
        im = config(img, name)
        t = time.perf_counter()
        im2 = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA if name == "C" else cv2.INTER_LINEAR)
        p = rule(cell_features(im2, colour)) if name == "A" else predict_knn(im2, colour)[0]
        ms += time.perf_counter() - t; preds.append(p)
    tr = [d[1] for d in eval_set]
    R["t9"][name] = dict(acc=round(100 * np.mean([p == t for p, t in zip(preds, tr)]), 1),
        escaped=int(sum(p == "ok" and t != "ok" for p, t in zip(preds, tr))),
        false_reject=int(sum(p != "ok" and t == "ok" for p, t in zip(preds, tr))), ms=round(ms / len(tr) * 1000, 1))

# ---------------- Task 10: 0.1 mm at 0.8 m/s ----------------
R["t10"] = {"A": dot_test(0.1, 800, 0.1, 0.075), "B": dot_test(0.03, 800, 0.1, 120 / 4096),
            "C_backlit": dot_test(0.03, 800, 0.1, 120 / 4096, depth=180), "old": dot_test(1.0, 800, 0.1, 0.075)}
img = np.full((3000, 4096, 3), 120, np.uint8); t = time.perf_counter()
for _ in range(5): cv2.findContours(cv2.threshold(cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), 6), 150, 255, 0)[1], 0, 2)
R["t10_ms12mp"] = round((time.perf_counter() - t) / 5 * 1000, 1)
R["T"] = T
json.dump(R, open("results.json", "w"), indent=1, default=float)
print(json.dumps(R, default=float))
