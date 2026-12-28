"""Independent fictional rows, not sampled from or derived from student records."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate():
    rng=np.random.default_rng(1234)
    n=640
    study=rng.integers(1,45,n)
    attendance=rng.integers(60,101,n)
    previous=rng.integers(50,101,n)
    sleep=rng.integers(4,11,n)
    tutoring=rng.integers(0,9,n)
    activity=rng.integers(0,7,n)
    extra=rng.choice(['Yes','No'],n)
    score=np.rint(63+0.25*(study-20)+0.12*(attendance-80)+0.10*(previous-75)
                 +0.3*(sleep-7)+0.24*tutoring+0.15*activity+0.5*(extra=='Yes')+rng.normal(0,3,n))
    return pd.DataFrame({"Hours_Studied":study,"Attendance":attendance,"Previous_Scores":previous,
                         "Sleep_Hours":sleep,"Tutoring_Sessions":tutoring,"Physical_Activity":activity,
                         "Extracurricular_Activities":extra,"Exam_Score":np.clip(score,0,100).astype(int)})

if __name__ == '__main__':
    path=Path(__file__).parent/'data'/'demo_student_performance.csv'
    path.parent.mkdir(exist_ok=True); generate().to_csv(path,index=False)
    print(f"Generated {len(generate())} fictional rows at {path.name}")
