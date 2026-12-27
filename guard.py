import csv
from pathlib import Path
from study import run
if __name__=='__main__':
    Path('evidence').mkdir(exist_ok=True)
    with open('evidence/guard.csv','w') as f:
        w=None
        for rep in range(200,216):
            for curve in (False,True):
                for row in run(rep,curve,.02,False,[7,19,31],['D','spread','target','guard'],True):
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=row);w.writeheader()
                    w.writerow(row)
            f.flush()
