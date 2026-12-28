"""Instance segmentation comparison (needs: pip install ultralytics)."""
import cv2, time
from ultralytics import SAM
model = SAM("sam2_t.pt")
for i in range(1, 11):
    img = cv2.imread(f"strip_{i:02d}.png")
    t = time.perf_counter(); r = model(img, verbose=False)[0]; dt = time.perf_counter()-t
    areas = [int(m.sum()) for m in r.masks.data] if r.masks else []
    print(i, "tablet masks:", sum(2500 < a < 7000 for a in areas), "areas:", areas, f"{dt:.2f} s")
    cv2.imwrite(f"sam_{i:02d}.png", r.plot())
