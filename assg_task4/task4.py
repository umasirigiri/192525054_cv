"""Task 4: 4-, 8- and m-connectivity for counting tablets and chips."""
import cv2, numpy as np, time, json
rng = np.random.default_rng(54)
N4 = [(-1,0),(1,0),(0,-1),(0,1)]; ND = [(-1,-1),(-1,1),(1,-1),(1,1)]

def m_label(b):                                   # own m-connectivity labelling (flood fill)
    H, W = b.shape; on = b > 0; lab = np.zeros((H,W), np.int32); n = 0
    inside = lambda r,c: 0 <= r < H and 0 <= c < W and on[r,c]
    for r, c in zip(*np.nonzero(on)):
        if lab[r,c]: continue
        n += 1; lab[r,c] = n; stack = [(r,c)]
        while stack:
            y, x = stack.pop()
            nb = [(y+dy, x+dx) for dy,dx in N4]
            # diagonal link only if the two shared 4-neighbours are both background
            nb += [(y+dy, x+dx) for dy,dx in ND if not inside(y+dy,x) and not inside(y,x+dx)]
            for p, q in nb:
                if inside(p,q) and not lab[p,q]: lab[p,q] = n; stack.append((p,q))
    return n, lab

def label(b, k):
    if k == "m": return m_label(b)
    n, lab = cv2.connectedComponents(b, connectivity=k); return n-1, lab

def pat(rows): return np.array([[255 if ch == "1" else 0 for ch in r] for r in rows], np.uint8)
def disc(h, w, circles):
    m = np.zeros((h,w), np.uint8)
    for x,y,r in circles: cv2.circle(m, (x,y), r, 255, -1)
    return m
diag = pat(["10000","01000","00100","00010","00001"])
crescent = pat(["000111","001000","010000","010000","001000","000111"])
double = pat(["011","010","100"])
noisy = disc(60,60,[(30,30,15)]); noisy[[5,10,11,50,51],[5,50,51,8,9]] = 255
near = pat(["1110000","1110000","1110000","0001110","0001110","0001110"])
PAT = [("Diagonal line",diag,1),("Crescent (broken tablet)",crescent,1),("Double path",double,1),
       ("Disc with noise pixels",noisy,1),("Two diagonally touching tablets",near,2)]

CENTRES = [(90+180*c, 170+260*r) for r in range(2) for c in range(5)]
CASES = [("good",10,0),("good",10,0),("missing",9,0),("missing",9,0),("chip 0.8 mm",9,1),
         ("chip 2 mm",9,1),("chip 0.2 mm",10,0),("touching pair",10,0),("touching pair",10,0),("good",10,0)]
def strip(kind):
    g = np.full((600,900), 135, np.uint8); cen = list(CENTRES); bad = int(rng.integers(5))
    if kind == "touching pair": cen[1] = (cen[0][0]+80, cen[0][1])
    for i,(x,y) in enumerate(cen):
        if kind == "missing" and i == bad: continue
        cv2.circle(g, (x,y), 40, 215, -1)
        if kind.startswith("chip") and i == bad:
            depth = int(float(kind.split()[1])*10)
            cv2.circle(g, (x+40-depth+12, y), 12, 135, -1)
    g = np.clip(g + rng.normal(0,3,g.shape), 0, 255).astype(np.uint8)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]

def analyse(b, k):                                # returns intact count, chipped count, areas
    n, lab = label(b, k); intact = chips = 0; areas = []
    for i in range(1, n+1):
        m = (lab == i).astype(np.uint8); a = int(m.sum())
        if a < 500: continue                      # noise
        cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:,0]
        parts = max(1, round(a/5025))             # touching tablets: estimate number by area
        areas.append(a)
        if parts > 1: intact += parts; continue
        x,y,w,h = cv2.boundingRect(cnt)
        c = np.array([x+(w-1)/2, y+(h-1)/2])
        for cx, cy in CENTRES:                    # calibrated tablet position (+/-1 mm)
            if np.hypot(*(c-[cx,cy])) < 30: c = np.array([cx,cy])
        depth = 40 - np.linalg.norm(cnt-c, axis=1).min()
        if depth > 4: chips += 1                  # more than 0.4 mm
        else: intact += 1
    return intact, chips, areas

res = {"patterns": [], "strips": [], "time": {}}
for name, b, true in PAT:
    res["patterns"].append([name, true] + [label(b,k)[0] for k in (4,8,"m")])
show = []
for i,(kind,ti,tc) in enumerate(CASES,1):
    b = strip(kind); cv2.imwrite(f"strip_{i:02d}.png", b); row = [i, kind, f"{ti} / {tc}"]
    for k in (4,8,"m"):
        t = time.perf_counter(); label(b,k); res["time"].setdefault(str(k),[]).append((time.perf_counter()-t)*1000)
        a, c, areas = analyse(b,k); row.append(f"{a} / {c}")
    res["strips"].append(row)
    if i in (1,3,6,8):
        n, lab = label(b,8)
        col = cv2.applyColorMap((lab*255//max(n,1)).astype(np.uint8), cv2.COLORMAP_JET); col[lab==0] = 0
        cv2.putText(col, f"Strip {i}: {kind}, components={n}", (20,40), 0, 1, (255,255,255), 2); show.append(col)
cv2.imwrite("labelled.png", np.vstack([np.hstack(show[:2]), np.hstack(show[2:])]))

# distances: diameter at 0 and 45 degrees, and gaps between neighbours (10 px = 1 mm)
def dist(p,q):
    d = np.abs(np.subtract(p,q)).astype(float)
    return [round(float(v)/10,2) for v in (np.hypot(*d), d.sum(), d.max())]
o = round(40/2**0.5); e = round((np.hypot(180,260)-40)/np.hypot(180,260)*1000)/1000
u = np.array([180,260])/np.hypot(180,260)
res["dist"] = [["Diameter, horizontal","8.0"]+dist((50,170),(130,170)),
    ["Diameter, 45 degrees","8.0"]+dist((90-o,170-o),(90+o,170+o)),
    ["Gap, same row","10.0"]+dist((130,170),(230,170)),
    ["Gap, diagonal neighbour",str(round((np.hypot(180,260)-80)/10,2))]+
    dist(tuple(np.round([90,170]+40*u).astype(int)), tuple(np.round([270,430]-40*u).astype(int)))]
res["time"] = {k: round(float(np.median(v)),2) for k,v in res["time"].items()}
json.dump(res, open("results.json","w")); print(json.dumps(res))
