from pathlib import Path
import csv,json
import numpy as np
from core.steganography import load_rgb,capacity_bits,extract
from core.dataset_preparation import generate_pair
from core.image_quality import measure
ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'evidence/dataset_100'
results=[]
with (base/'embedding_report.csv').open() as f:
    for row in csv.DictReader(f):
        folder=base/row['split']; name=row['filename']
        cover=load_rgb(folder/'cover'/name); original=load_rgb(folder/'stego'/name)
        new,message=generate_pair(cover,name)
        q=measure(cover,new)
        results.append(dict(filename=name,split=row['split'],pixels_match=bool(np.array_equal(new,original)),recovery_match=extract(original)==message,capacity_match=capacity_bits(cover)==int(row['capacity_bits']),changed_pixels_match=q['changed_pixels']==int(row['changed_pixels'])))
output=ROOT/'experiments/core_regression.csv'
with output.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
summary={k:sum(r[k] for r in results) for k in list(results[0])[2:]}; summary['pairs']=len(results)
(ROOT/'experiments/core_regression.json').write_text(json.dumps(summary,indent=2))
print(summary)
assert all(v==len(results) for v in summary.values())
