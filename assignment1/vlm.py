"""Vision-language model check: 10 strips, fixed prompt, two runs (LLaVA-1.5-7B)."""
import time, csv
from PIL import Image
from transformers import pipeline

PROMPT = ("USER: <image>\nThis is a 10-tablet blister strip. Is any tablet missing, broken or "
          "wrong-coloured, or is there a pin-hole, smudge or foreign mark? "
          "Answer ACCEPT or REJECT, then one reason. ASSISTANT:")
pipe = pipeline("image-text-to-text", model="llava-hf/llava-1.5-7b-hf")
with open("vlm.csv", "w", newline="") as f:
    out = csv.writer(f)
    for run in (1, 2):
        for s in [1, 2, 11, 16, 21, 26, 27, 31, 36, 37]:
            t = time.perf_counter()
            ans = pipe(text=PROMPT, images=Image.open(f"strips/strip_{s:02d}.png"),
                       max_new_tokens=40, do_sample=False, return_full_text=False)
            out.writerow([run, s, ans[0]["generated_text"].strip(), round(time.perf_counter()-t, 2)])
