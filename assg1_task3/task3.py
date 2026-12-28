"""Task 3: RGB vs HSV vs L*a*b* (and ResNet-18) for tablet colour classification."""
import cv2, numpy as np, time, os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from resnet import embed

NAMES = ["white", "yellow", "pink"]
BASE = [(232,232,232), (90,215,235), (170,150,235)]          # BGR
rng = np.random.default_rng(54)
ROI = np.zeros((100,100), np.uint8); cv2.circle(ROI, (50,50), 36, 255, -1)

def tablet(c):
    img = np.full((100,100,3), 135.0)                        # foil
    col = np.array(BASE[c]) + rng.normal(0,5,3)
    if c == 2: col[0] += rng.uniform(-30,15)                 # pink shade: hue either side of 0
    cv2.circle(img, (50,50), 40, tuple(map(float,col)), -1)
    img *= np.linspace(0.93,1.05,100)[None,:,None]
    return np.clip(img + rng.normal(0,3,img.shape), 0, 255).astype(np.uint8)

def light(img, g): return np.clip(img*g, 0, 255).astype(np.uint8)
def glare(img):
    out = img.copy(); cv2.ellipse(out, (38,38), (18,12), -30, 0, 360, (255,255,255), -1); return out

def rgb(img):                                                # A: raw channel thresholds
    b, g, r = np.median(img[ROI>0], axis=0)
    if b > 195: return 0
    return 1 if g > 185 else 2

def hsv(img, wrap=True):                                     # B: hue, S/V mask
    p = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[ROI>0].astype(int)
    p = p[~((p[:,2] > 250) & (p[:,1] < 20))] if np.median(p[:,1]) > 40 else p   # drop highlights
    if np.median(p[:,1]) < 40: return 0
    h = p[p[:,1] >= 40, 0]
    if np.mean((h >= 15) & (h <= 40)) > 0.5: return 1
    pink = (h >= 140) | ((h < 15) & wrap)
    return 2 if pink.mean() > 0.5 else -1

def ab(img): return np.median(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[ROI>0,1:].astype(float), axis=0)
REF = [ab(np.full((100,100,3), c, np.uint8)) for c in BASE]
def lab(img): return int(np.argmin([np.linalg.norm(ab(img)-r) for r in REF]))   # C: Delta E (a*, b*)

y = [c for c in range(3) for _ in range(10)]
bright = [tablet(c) for c in y]
sets = {"Bright (1.0)": bright, "Dim (0.5)": [light(i,0.5) for i in bright],
        "Glare": [glare(i) for i in bright]}
os.makedirs("tablets", exist_ok=True)
for n,(i,c) in enumerate(zip(bright,y)): cv2.imwrite(f"tablets/{NAMES[c]}_{n:02d}.png", i)
E = np.array([embed(i) for i in bright])                    # nearest class mean, leave-one-out
def resnet(img, n):
    keep = np.arange(30) != n
    cent = [E[keep & (np.array(y) == c)].mean(0) for c in range(3)]
    return int(np.argmax([embed(img) @ r / np.linalg.norm(r) for r in cent]))
methods = {"RGB": rgb, "HSV": hsv, "Lab": lab, "ResNet-18": resnet}
acc, ms = {}, {}
for m, f in methods.items():
    for s, imgs in sets.items():
        t = time.perf_counter(); pred = [f(i,n) if m == "ResNet-18" else f(i) for n,i in enumerate(imgs)]; ms.setdefault(m, []).append((time.perf_counter()-t)/30*1000)
        acc[m,s] = 100*np.mean(np.array(pred) == y)
        print(m, s, round(acc[m,s],1))
    print(m, "ms", round(np.median(ms[m]),3))
print("HSV no wrap", 100*np.mean([hsv(i,False) == c for i,c in zip(bright,y)]))
print("RGB order swapped", 100*np.mean([rgb(i[:,:,::-1]) == c for i,c in zip(bright,y)]))

fig, ax = plt.subplots(2,3, figsize=(10,6))
for row, s in enumerate(["Bright (1.0)", "Dim (0.5)"]):
    for c, col in enumerate(["grey","orange","deeppink"]):
        ims = [i for i,k in zip(sets[s],y) if k == c]
        v = np.array([np.median(i[ROI>0],axis=0) for i in ims])
        h = np.array([np.median(cv2.cvtColor(i,cv2.COLOR_BGR2HSV)[ROI>0],axis=0) for i in ims])
        a = np.array([ab(i) for i in ims])
        for j,(xx,yy) in enumerate([(v[:,0],v[:,1]), (h[:,0],h[:,1]), (a[:,0],a[:,1])]):
            ax[row,j].scatter(xx,yy,c=col,label=NAMES[c],s=18)
    for j,(t,xl,yl) in enumerate([("RGB","B","G"),("HSV","H","S"),("Lab","a*","b*")]):
        ax[row,j].set(title=f"{t}, {s}", xlabel=xl, ylabel=yl)
ax[0,0].legend(); plt.tight_layout(); plt.savefig("plots.png", dpi=130)
a = np.full((1,1),200,np.uint8); b = np.full((1,1),100,np.uint8)
print("cv2.add", cv2.add(a,b).ravel(), "numpy", a+b, "shape", bright[0].shape, bright[0].dtype)
