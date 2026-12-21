"""Make fictional two-message incident threads for a controlled triage exercise."""
import csv, random
from pathlib import Path
r=random.Random(731)
services=['checkout','identity','gateway','search','storage','mail','billing','payments']
signals=['requests time out','clients report errors','latency increased','connections reset','queue growing','restart observed']
impact=['all requests blocked','several customers affected','sporadic failures','no visible impact','one report so far','impact unknown']
fix=['no workaround','workaround available','rollback underway','retry successful','investigation pending']
with Path(__file__).with_name('issues.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['id','thread','service','title','body','urgent'])
 for i in range(500):
  svc=r.choice(services)
  env=r.choice(['production','production','production','staging','sandbox'])
  a,b,c=r.randrange(6),r.randrange(6),r.randrange(5)
  score=(1.5 if env=='production' else -1.2)+[1.4,.9,0,.1,.3,-.3][a]+[2.5,1.6,0,-1.6,-.4,.2][b]+[1.1,-.4,.3,-1,0][c]
  urgent=int(score+r.gauss(0,1.15)>3.75)
  for j in range(2):
   note=r.choice(['before release','after maintenance','since this morning','during rollout','after failover'])
   title=f"{svc} {signals[a]} in {env}"
   body=f"{impact[b] if j or r.random()<.72 else 'impact under review'}. {fix[c] if j else note}. {r.choice(['Please check','Can you confirm','Review requested'])}."
   w.writerow([f'M{i:03}-{j}',f'T{i:03}',svc,title,body,urgent])
