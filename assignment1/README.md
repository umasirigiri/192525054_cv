# ITA0516 Computer Vision - Assignment 1, Task 1
**S. Uma (192525054)**

Comparison of manual, enhancement-aided and automated inspection of tablet blister strips.

![Sample strips](samples.png)

## Run
    pip install -r requirements.txt
    python blister.py          # creates synthetic strips and runs approach C
    python grade.py A E1 1     # human grading (approach, evaluator, round); also B
    python kappa.py            # agreement and timing from human.csv
    python vlm.py              # LLaVA check (GPU recommended)

## Status
- Approach C on 40 synthetic images: 25/25 programmed defects detected, 0/5 unseen hair marks detected.
- Manual grading (A, B) and the vision-language model test are not yet recorded.
