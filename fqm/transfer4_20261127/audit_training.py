"""Audit only the 8000 labeled images; never open competition test images or scores."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.fft import dctn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
FOLDS={
 'w500_fake256': ['real_w500','fake_native_256'],
 'mid_fake512': ['real_mid','fake_native_512'],
 'small_large_fake128_1024': ['real_small','real_large','fake_native_128','fake_native_1024']}

def read(path):
 with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))

def dump(path,value):
 Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def packed(bits):
 return int.from_bytes(np.packbits(bits.reshape(-1)).tobytes(),'little')

def render(row):
 with Image.open(REPO/row['path']) as image:
  assert image.size==(512,512) and image.mode=='RGB' and image.format=='PNG'
  pixels=np.asarray(image)
  pixel_hash=sha256(pixels.tobytes()).hexdigest()
  gray=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
  frequency=dctn(gray,type=2,norm='ortho')[:8,:8].copy()
  threshold=np.median(frequency.reshape(-1)[1:])
  bits=frequency>threshold;bits[0,0]=False
  phash=packed(bits)
  gray9=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS))
  dhash=packed(gray9[:,1:]>gray9[:,:-1])
  thumb=np.asarray(image.resize((24,24),Image.Resampling.LANCZOS)).copy()
 return dict(image_id=row['image_id'],role=row['role'],source=row['source'],label=int(row['label']),
             pixel_sha256=pixel_hash,phash=phash,dhash=dhash),thumb

def feature_probe(rows):
 audits={r['image_id']:r for r in read(REPO/'fqm/runs/audit_new_20261125/images.csv') if r['image_id'].startswith('train_')}
 keys=('laplacian','parity','block8','gray_std','lap_norm','nyq','high','sat','clip_low','clip_high')
 def vector(row):
  a=audits[row['image_id']]
  return [float(a[k]) for k in keys]+json.loads(a['rgb_mean'])+json.loads(a['rgb_std'])
 x=np.array([vector(r) for r in rows]);y=np.array([int(r['label']) for r in rows])
 train=np.array([r['role']=='train' for r in rows]);selection=np.array([r['role']=='select' for r in rows])
 def check(fit,held):
  model=HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=15,
     l2_regularization=2,min_samples_leaf=25,early_stopping=False,random_state=42)
  labels=y[fit];weights=np.array([len(labels)/(2*np.sum(labels==label)) for label in labels])
  model.fit(x[fit],labels,sample_weight=weights)
  scores=model.predict_proba(x[held])[:,1];truth=y[held]
  return dict(train_n=int(fit.sum()),heldout_n=int(held.sum()),auroc=float(roc_auc_score(truth,scores)),
    balanced_accuracy=float(balanced_accuracy_score(truth,scores>=.5)),
    real_recall=float(np.mean(scores[truth==0]<.5)),fake_recall=float(np.mean(scores[truth==1]>=.5)))
 report={'fixed_selection':check(train,selection),'source_holdouts':{},'features':list(keys)+['rgb_mean_3','rgb_std_3']}
 for name,groups in FOLDS.items():
  held=train&np.array([r['source'] in groups for r in rows])
  report['source_holdouts'][name]=check(train&~held,held)
 return report

def main():
 started=time.monotonic()
 rows=read(REPO/'fqm/transfer3_20261127/protocol/manifest.csv')
 assert Counter(r['role'] for r in rows)=={'train':6400,'select':800,'calibrate':400,'review':400}
 features=feature_probe(rows)
 dump(HERE/'pixel_feature_probe.json',features)
 print(json.dumps(features),flush=True)
 results=[];thumbs=[]
 with ThreadPoolExecutor(max_workers=8) as pool:
  for index,(result,thumb) in enumerate(pool.map(render,rows),start=1):
   results.append(result);thumbs.append(thumb)
   if index%1000==0:print('labeled image hashes',index,flush=True)
 with (HERE/'labeled_hashes.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
 groups=defaultdict(list)
 for r in results:groups[r['pixel_sha256']].append(r)
 duplicate_groups=[v for v in groups.values() if len(v)>1]
 exact_cross=[v for v in duplicate_groups if any(r['role']=='train' for r in v) and any(r['role']!='train' for r in v)]
 train_ids=[i for i,r in enumerate(results) if r['role']=='train']
 val_ids=[i for i,r in enumerate(results) if r['role']!='train']
 phashes=np.array([results[i]['phash'] for i in train_ids],dtype=np.uint64)
 popcount=np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
 nearest=[];near_duplicates=[];thumbs=np.stack(thumbs)
 for i in val_ids:
  xor=(phashes^np.uint64(results[i]['phash'])).view(np.uint8).reshape(-1,8)
  distances=popcount[xor].sum(axis=1)
  j=train_ids[int(np.argmin(distances))]
  nearest.append(dict(image_id=results[i]['image_id'],role=results[i]['role'],
      train_id=results[j]['image_id'],phash_distance=int(distances.min())))
  for pos in np.flatnonzero(distances<=4):
   j=train_ids[int(pos)]
   difference=float(np.abs(thumbs[i].astype(np.float32)-thumbs[j].astype(np.float32)).mean())
   dhash_distance=(results[i]['dhash']^results[j]['dhash']).bit_count()
   if difference<=5 and dhash_distance<=6:
    near_duplicates.append(dict(image_id=results[i]['image_id'],role=results[i]['role'],
       train_id=results[j]['image_id'],phash_distance=int(distances[pos]),
       dhash_distance=dhash_distance,thumbnail_mae=difference,
       same_label=results[i]['label']==results[j]['label']))
 report={'scope':'labeled_8000_only_no_test','pixel_exact_duplicate_groups':duplicate_groups,
   'pixel_exact_cross_train_val':exact_cross,'near_duplicate_candidates':near_duplicates,
   'near_duplicate_definition':'pHash<=4 and dHash<=6 and RGB24 thumbnail MAE<=5; candidates require interpretation',
   'nearest_phash_distance_quantiles':np.quantile([r['phash_distance'] for r in nearest],[0,.1,.5,.9,1]).tolist(),
   'roles':dict(Counter(r['role'] for r in rows)), 'seconds':time.monotonic()-started,
   'pixel_feature_probe':features}
 dump(HERE/'training_audit.json',report)
 dump(HERE/'nearest_labeled_pairs.json',nearest)
 print(json.dumps({k:v for k,v in report.items() if k!='pixel_feature_probe'}),flush=True)

if __name__=='__main__':main()
