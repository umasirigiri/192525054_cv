"""Cohen's kappa (inter- and intra-rater) and mean decision time from human.csv."""
import csv
from itertools import combinations

def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n                       # observed agreement
    pe = sum((a.count(c)/n) * (b.count(c)/n) for c in set(a + b))    # chance agreement
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)

data, times = {}, {}
for ap, rater, rnd, strip, dec, sec in csv.reader(open("human.csv")):
    data.setdefault((ap, rater, rnd), {})[int(strip)] = dec
    times.setdefault(ap, []).append(float(sec))
vec = lambda k: [data[k][s] for s in sorted(data[k])]

for ap in sorted(times):
    raters = sorted({k[1] for k in data if k[0] == ap})
    for r in sorted({k[2] for k in data if k[0] == ap}):
        for x, y in combinations(raters, 2):
            print(ap, "inter", x, y, "round", r, round(kappa(vec((ap,x,r)), vec((ap,y,r))), 3))
    for x in raters:
        if (ap,x,"1") in data and (ap,x,"2") in data:
            print(ap, "intra", x, round(kappa(vec((ap,x,"1")), vec((ap,x,"2"))), 3))
    t = sum(times[ap]) / len(times[ap])
    print(ap, "mean s/strip", round(t, 2), "strips/s", round(1/t, 2))
