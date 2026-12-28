"""Approaches A (raw view) and B (enhanced view): record each human decision and its time.
Usage: python grade.py A E1 1     (approach, evaluator, round)"""
import cv2, csv, sys, time, random
from blister import enhance

approach, rater, rnd = sys.argv[1], sys.argv[2], sys.argv[3]
order = list(range(1, 41)); random.shuffle(order)      # random order hides patterns
with open("human.csv", "a", newline="") as f:
    out = csv.writer(f)
    for s in order:
        img = cv2.imread(f"strips/strip_{s:02d}.png")
        view = img if approach == "A" else enhance(img)
        cv2.imshow("a = accept, r = reject", view)
        start = time.perf_counter()
        key = 0
        while key not in (ord("a"), ord("r")):
            key = cv2.waitKey(0) & 0xFF
        out.writerow([approach, rater, rnd, s, "accept" if key == ord("a") else "reject",
                      round(time.perf_counter() - start, 3)])
cv2.destroyAllWindows()
