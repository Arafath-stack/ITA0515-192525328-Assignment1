"""ITA0515 - additional experiments (run after cv_assignment.py, same folder).
Needs: pip install torch ultralytics timm ; plus weight files sam2_t.pt, yolov8n-seg.pt, resnet18_a1_0-d63eafa0.pth"""
import cv2, numpy as np, json, time, torch, timm
from ultralytics import YOLO, SAM
# Re-use the generator, features and KNN classifier of the main program
exec(open("cv_assignment.py").read().split("low = lambda d:")[0])
rng = np.random.default_rng(7); X_ = {}

# --- Task 4: pretrained instance segmentation on 10 strips ---
strips = [make_strip(["ok", "missing", "broken"][i % 3], "yellow", glare=i > 5) for i in range(10)]
truth = [9 if i % 3 == 1 else 10 for i in range(10)]
for name, model in (("yolo", YOLO("yolov8n-seg.pt")), ("sam", SAM("sam2_t.pt"))):
    counts, t = [], time.perf_counter()
    for img, off, _ in strips:
        if name == "yolo":
            res = model(img, verbose=False)[0]; counts.append(len(res.boxes))
        else:   # SAM 2: one point prompt at each of the 10 cavity positions
            n = 0
            res = model(img, points=[[list(map(int, c))] for c in CENTRES], labels=[[1]] * 10, verbose=False)[0]
            for m, c in zip(res.masks.data.cpu().numpy(), CENTRES):
                pass
                mb = m.astype(bool) & (img[..., 0] < 140) & (img[..., 2] > 140); part = img[mb]; area = mb.sum() / (np.pi * TR**2)
                yellow = len(part) and part[:, 0].mean() < 140 and part[:, 2].mean() > 140
                n += int(bool(yellow) and .6 < area < 1.3)
            counts.append(n)
    X_[name] = dict(counts=counts, truth=truth, correct=int(sum(a == b for a, b in zip(counts, truth))),
                    s=round((time.perf_counter() - t) / 10, 2))
    print(name, X_[name], flush=True)

# --- Task 3: ResNet-18 embedding versus colour spaces ---
net = timm.create_model("resnet18", num_classes=0)
sd = torch.load("resnet18_a1_0-d63eafa0.pth", map_location="cpu")
net.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}); net.eval()
def emb(p):
    x = cv2.resize(p, (224, 224))[:, :, ::-1].astype(np.float32) / 255
    x = (x - [.485, .456, .406]) / [.229, .224, .225]
    with torch.no_grad(): return net(torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)))[0].numpy()
def tabs(g):
    out = []
    for i in range(30):
        n = list(COL)[i % 3]; p = np.array(COL[n], float) + rng.normal(0, 6, 3)
        out.append((np.clip(p * g * rng.uniform(.93, 1.07) + rng.normal(0, 3, (60, 60, 3)), 0, 255).astype(np.uint8), n))
    return out
ref = tabs(1.0); cen = {n: np.mean([emb(p) for p, m in ref if m == n], 0) for n in COL}
t = time.perf_counter(); X_["resnet"] = {}
for key, g in (("same", 1.0), ("dim75", .75), ("dim50", .5)):
    X_["resnet"][key] = round(100 * np.mean([min(cen, key=lambda n: np.linalg.norm(emb(p) - cen[n])) == m for p, m in tabs(g)]), 1)
X_["resnet"]["ms"] = round((time.perf_counter() - t) / 90 * 1000, 1)

# --- Task 8: homomorphic filtering, log f = log i + log r ---
yy, xx = np.mgrid[0:300, 0:400]
illum = .55 + .45 * np.exp(-((xx - 120)**2 + (yy - 90)**2) / (2 * 170**2))
def homo(f):    # high-pass the log image to suppress slowly varying illumination
    l = np.log1p(f).astype(np.float32)
    return np.exp(l - cv2.GaussianBlur(l, (0, 0), 15))
S = []
for i in range(400):
    r = np.full((300, 400), 200.)
    if i % 2: cv2.circle(r, (int(rng.integers(20, 380)), int(rng.integers(20, 280))), 4, 165, -1)
    S.append(cv2.GaussianBlur(homo(r * illum + rng.normal(0, 2, r.shape)).astype(np.float32), (5, 5), 0).min())
S = np.array(S); L = np.arange(400) % 2
th = max(np.linspace(S.min(), S.max(), 300), key=lambda t: ((S[:200] < t) == L[:200]).mean())
X_["homo"] = [int(((S[200:] < th) & (L[200:] == 1)).sum()), int(((S[200:] < th) & (L[200:] == 0)).sum())]

# --- Task 9: fair 2 MP versus 6 MP test: render the scene at double resolution ---
def render(cls, colour):
    k = 2; img = np.full((2400, 3200, 3), 45, np.uint8); dx, dy = rng.integers(-13, 14, 2) * k
    cv2.rectangle(img, (400 + dx, 400 + dy), (2800 + dx, 2000 + dy), (135, 135, 138), -1)
    bad = rng.integers(10)
    for i, (x, y) in enumerate(base_c):
        c = (int(x * k + dx), int(y * k + dy)); col = COL[colour]; st = cls if i == bad else "ok"
        cv2.circle(img, c, (base_t + 14) * k, (112, 112, 115), -1, cv2.LINE_AA)
        if st == "missing": continue
        if st == "wrong": col = COL[[n for n in COL if n != colour][rng.integers(2)]]
        cv2.circle(img, c, base_t * k, col, -1, cv2.LINE_AA)
        if st == "broken":
            a = rng.uniform(0, 6.283); br = int(rng.integers(12, 32)) * k
            cv2.circle(img, (int(c[0] + base_t * k * np.cos(a)), int(c[1] + base_t * k * np.sin(a))), br, (112, 112, 115), -1, cv2.LINE_AA)
    return np.clip(img * rng.uniform(.85, 1.1) + rng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
base_c, base_t = list(CENTRES), TR
res = {"2 MP": [], "6 MP": []}; labels = []
for i in range(120):
    cls = CLASSES[i % 4]; colour = list(COL)[i % 3]; master = render(cls, colour); labels.append(cls)
    for name, k in (("2 MP", 1.0), ("6 MP", 1.875)):     # 1600 px and 3000 px wide
        im = cv2.resize(master, (int(1600 * k), int(1200 * k)), interpolation=cv2.INTER_AREA)
        CENTRES = [(x * k, y * k) for x, y in base_c]; TR = int(round(base_t * k))
        W0 = locate; 
        g = cv2.threshold(cv2.cvtColor(im, 6), 80, 255, 0)[1]
        bx, by, bw, bh = cv2.boundingRect(max(cv2.findContours(g, 0, 2)[0], key=cv2.contourArea))
        off = (int(bx + bw / 2 - 800 * k), int(by + bh / 2 - 600 * k))
        locate = lambda _img, o=off: o
        t = time.perf_counter(); p = rule(cell_features(im, colour)); ms = (time.perf_counter() - t) * 1000
        locate = W0; res[name].append((p, ms))
CENTRES, TR = base_c, base_t
X_["res"] = {n: dict(acc=round(100 * np.mean([p == l for (p, _), l in zip(v, labels)]), 1),
                     escaped=int(sum(p == "ok" and l != "ok" for (p, _), l in zip(v, labels))),
                     false_reject=int(sum(p != "ok" and l == "ok" for (p, _), l in zip(v, labels))),
                     ms=round(float(np.mean([m for _, m in v])), 1)) for n, v in res.items()}

# --- Task 10: reflected versus transmitted light for a hairline crack ---
def scene(crack, back):
    im = np.full((200, 200), 30. if back else 120.)
    cv2.circle(im, (100, 100), 80, 90. if back else 205., -1)
    if crack and back:      # crack passes more light; assumed invisible in reflection
        a = rng.uniform(0, 3.14); d = (int(60 * np.cos(a)), int(60 * np.sin(a)))
        cv2.line(im, (100 - d[0], 100 - d[1]), (100 + d[0], 100 + d[1]), 135., 3)
    return np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.float32)
m = np.zeros((200, 200), np.uint8); cv2.circle(m, (100, 100), 72, 255, -1)
X_["trans"] = {}
for name, back in (("reflected", False), ("transmitted", True)):
    s = np.array([np.percentile(cv2.GaussianBlur(scene(i % 2, back), (3, 3), 0)[m > 0], 99.5) for i in range(400)])
    L = np.arange(400) % 2
    th = max(np.linspace(s.min(), s.max(), 300), key=lambda t: ((s[:200] > t) == L[:200]).mean())
    X_["trans"][name] = round(100 * float(((s[200:] > th) == L[200:]).mean()), 1)
cv2.imwrite("transmission.png", np.hstack([scene(1, False), scene(1, True)]).astype(np.uint8))

# --- Task 1: 10 unlabelled images for the vision-language model ---
pick = []; key = []
for i in range(10):
    cls = CLASSES[rng.integers(4)]; colour = list(COL)[rng.integers(3)]
    img = make_strip(cls, colour)[0]; key.append([cls, rule(cell_features(img, colour))])
    t_ = cv2.resize(img[180:1020, 180:1420], (620, 420), interpolation=cv2.INTER_AREA)
    cv2.putText(t_, f"{i+1}: batch {colour}", (8, 24), 0, .7, (255, 255, 255), 2); pick.append(t_)
cv2.imwrite("vlm.png", np.vstack([np.hstack(pick[i:i + 2]) for i in range(0, 10, 2)]))
json.dump(key, open("vlm_key.json", "w"))
json.dump(X_, open("extra.json", "w"), default=float); print(json.dumps(X_, default=float))
