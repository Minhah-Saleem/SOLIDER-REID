"""AG-ReID.v2 labels, directional retrieval and original-space diagnostics."""
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

PATTERN = re.compile(r'^(P\d+T\d+A([012]))C([023])F(\d+)([A-Za-z]*)$')
CAMERAS = {0:'Aerial',2:'Wearable',3:'CCTV'}
PROTOCOLS = {
    'aerial_to_ground':([0],[2,3]),'ground_to_aerial':([2,3],[0]),
    'aerial_to_wearable':([0],[2]),'aerial_to_cctv':([0],[3]),
    'wearable_to_aerial':([2],[0]),'cctv_to_aerial':([3],[0])}


def parse_image(path):
    path = Path(path)
    match = PATTERN.fullmatch(path.stem)
    if not match:
        raise ValueError(f'Unrecognized AG-ReID.v2 filename: {path}')
    identity,altitude,camera,frame,suffix = match.groups()
    if path.parent.name!=identity:
        raise ValueError(f'Folder/filename identity mismatch: {path}')
    return {'identity':identity,'camera':int(camera),'altitude':int(altitude),
            'frame':int(frame),'filename_suffix':suffix}


def scan(root,limit_identities=None,limit_per_camera=None):
    root = Path(root).resolve()
    rows = []
    for split in ('query','gallery'):
        directory = root/split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for folder,_,names in os.walk(directory):
            for name in sorted(names):
                path = Path(folder)/name
                if path.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.webp'}:
                    continue
                fields = parse_image(path)
                info = path.stat()
                rows.append({**fields,'split':split,'path':str(path),'relative_path':path.relative_to(root).as_posix(),
                             'bytes':info.st_size,'mtime_ns':info.st_mtime_ns})
    rows.sort(key=lambda r:(r['split']!='query',r['identity'],r['camera'],r['frame'],r['path']))
    if not rows:
        raise ValueError('No query/gallery images found')
    ids = {s:{r['identity'] for r in rows if r['split']==s} for s in ('query','gallery')}
    if ids['query']!=ids['gallery']:
        raise ValueError('Query/gallery identity sets differ; inspect the dataset')
    train_ids = {p.name for p in (root/'train_all').iterdir() if p.is_dir()} if (root/'train_all').is_dir() else set()
    if train_ids & ids['query']:
        raise ValueError('Full identity labels overlap train_all and the test split')
    original = {'query_images':sum(r['split']=='query' for r in rows),
                'gallery_images':sum(r['split']=='gallery' for r in rows),'test_identities':len(ids['query']),
                'train_folders_ignored':len(train_ids)}
    if limit_identities:
        selected = set(sorted(ids['query'])[:limit_identities])
        rows = [r for r in rows if r['identity'] in selected]
    if limit_per_camera:
        counts = Counter();filtered = []
        for row in rows:
            key = row['split'],row['identity'],row['camera']
            if counts[key]<limit_per_camera:
                filtered.append(row);counts[key]+=1
        rows = filtered
    signature_rows = [(r['relative_path'],r['identity'],r['camera'],r['bytes'],r['mtime_ns']) for r in rows]
    fingerprint = hashlib.sha256(json.dumps(signature_rows,separators=(',',':')).encode()).hexdigest()
    summary = {**original,'selected_query_images':sum(r['split']=='query' for r in rows),
        'selected_gallery_images':sum(r['split']=='gallery' for r in rows),
        'selected_identities':len({r['identity'] for r in rows}),
        'query_cameras':dict(Counter(CAMERAS[r['camera']] for r in rows if r['split']=='query')),
        'gallery_cameras':dict(Counter(CAMERAS[r['camera']] for r in rows if r['split']=='gallery')),
        'full_identity_rule':'Full P...T...A... label; never use the P number alone.',
        'filename_suffix_images':sum(bool(r['filename_suffix']) for r in rows),
        'validation_subset':bool(limit_identities or limit_per_camera),'fingerprint':fingerprint}
    for protocol,(qc,gc) in PROTOCOLS.items():
        summary[protocol] = {'queries':sum(r['split']=='query' and r['camera'] in qc for r in rows),
                             'gallery':sum(r['split']=='gallery' and r['camera'] in gc for r in rows)}
    return rows,summary


def rank_one(distance,identities,identity):
    order = np.argsort(distance,kind='stable')
    correct = identities[order]==identity
    if not correct.any():
        return None
    precision = np.cumsum(correct)/(np.arange(len(order))+1)
    pos = float(distance[identities==identity].min())
    other = distance[identities!=identity]
    neg = float(other.min()) if len(other) else None
    return {'AP':float(precision[correct].mean()),'rank1':float(correct[0]),'rank5':float(correct[:5].any()),
        'rank10':float(correct[:10].any()),'top1_identity':str(identities[order[0]]),
        'positive_gallery_images':int(correct.sum()),'nearest_true_distance':pos,
        'nearest_wrong_distance':neg,'identity_margin':neg-pos if neg is not None else None,
        'relative_margin':(neg-pos)/(neg+pos+1e-12) if neg is not None else None,
        'top1_gallery_position':int(order[0])}


def evaluate(features,records,block_size=32,progress=None):
    """Only cross-view directions; bounded score blocks, no score cutoff/RK."""
    results,all_rows = {},[]
    # Reuse each ground->aerial ranking for its camera-specific breakdown.
    for primary in ('aerial_to_ground','ground_to_aerial'):
        qc,gc = PROTOCOLS[primary]
        queries = [i for i,r in enumerate(records) if r['split']=='query' and r['camera'] in qc]
        gallery = [i for i,r in enumerate(records) if r['split']=='gallery' and r['camera'] in gc]
        if not queries or not gallery:
            raise ValueError(f'No valid query/gallery rows for {primary}')
        gids = np.asarray([records[i]['identity'] for i in gallery])
        gcams = np.asarray([records[i]['camera'] for i in gallery])
        gallery_features = np.asarray(features[gallery],dtype=np.float32)
        for start in range(0,len(queries),block_size):
            batch = queries[start:start+block_size]
            matrix = np.clip(1-np.asarray(features[batch])@gallery_features.T,0,2)
            for offset,index in enumerate(batch):
                record = records[index]
                settings = [(primary,np.arange(len(gallery)))]
                if primary=='aerial_to_ground':
                    settings += [('aerial_to_wearable',np.flatnonzero(gcams==2)),('aerial_to_cctv',np.flatnonzero(gcams==3))]
                else:
                    settings.append(('wearable_to_aerial' if record['camera']==2 else 'cctv_to_aerial',np.arange(len(gallery))))
                for protocol,columns in settings:
                    if not len(columns):
                        continue
                    metric = rank_one(matrix[offset,columns],gids[columns],record['identity'])
                    if metric is None:
                        continue
                    gallery_index = gallery[int(columns[metric.pop('top1_gallery_position')])]
                    all_rows.append({'protocol':protocol,'query_index':index,'identity':record['identity'],
                        'query_camera':record['camera'],'query_altitude':record['altitude'],
                        'query_path':record['path'],'top1_gallery_index':gallery_index,
                        'top1_gallery_path':records[gallery_index]['path'],**metric})
            if progress and ((start//block_size)%20==0 or start+block_size>=len(queries)):
                progress(f'{primary}: {min(start+block_size,len(queries))}/{len(queries)} queries')
    identity_rows = []
    for protocol,(qc,gc) in PROTOCOLS.items():
        subset = [r for r in all_rows if r['protocol']==protocol]
        if not subset:
            continue
        people = sorted({r['identity'] for r in subset})
        per_id = []
        for identity in people:
            chosen = [r for r in subset if r['identity']==identity]
            row = {'protocol':protocol,'identity':identity,'query_images':len(chosen),
                **{key:float(np.mean([r[key] for r in chosen])) for key in ('AP','rank1','rank5','rank10')}}
            identity_rows.append(row);per_id.append(row)
        candidate_queries = sum(r['split']=='query' and r['camera'] in qc for r in records)
        results[protocol] = {'queries':len(subset),'queries_without_positive_gallery':candidate_queries-len(subset),
            'gallery':sum(r['split']=='gallery' and r['camera'] in gc for r in records),'identities':len(people),
            'mAP':float(np.mean([r['AP'] for r in subset])),
            **{key:float(np.mean([r[key] for r in subset])) for key in ('rank1','rank5','rank10')},
            'identity_macro_mAP':float(np.mean([r['AP'] for r in per_id])),
            'identity_macro_rank1':float(np.mean([r['rank1'] for r in per_id])),
            'median_identity_margin':float(np.median([r['identity_margin'] for r in subset if r['identity_margin'] is not None]))
                                      if any(r['identity_margin'] is not None for r in subset) else None}
    return results,all_rows,identity_rows


def cohesion(features,records,progress=None):
    """Exact same-person medians on all test images; centroid LOO diagnostics."""
    groups = defaultdict(list)
    for index,row in enumerate(records):groups[row['identity']].append(index)
    ids = sorted(groups)
    sums = np.stack([np.asarray(features[groups[i]],dtype=np.float64).sum(axis=0) for i in ids])
    centers = sums/np.maximum(np.linalg.norm(sums,axis=1,keepdims=True),1e-12)
    statistics = []
    for identity_index,identity in enumerate(ids):
        indices = groups[identity]
        x = np.asarray(features[indices],dtype=np.float64)
        n = len(x)
        if n<2:
            continue
        d = np.clip(1-x@x.T,0,2)
        same = d[np.triu_indices(n,1)]
        cams = np.asarray([records[i]['camera'] for i in indices])
        cross = []
        for first in sorted(set(cams)):
            for second in sorted(set(cams)):
                if first<second:
                    cross.append(float(d[np.ix_(cams==first,cams==second)].mean()))
        own_vectors = sums[identity_index]-x
        own_vectors /= np.maximum(np.linalg.norm(own_vectors,axis=1,keepdims=True),1e-12)
        own = np.clip(1-np.sum(x*own_vectors,axis=1),0,2)
        wrong = np.clip(1-x@centers.T,0,2)
        wrong[:,identity_index] = np.inf
        closest = wrong.argmin(axis=1)
        negative = wrong[np.arange(n),closest]
        counts = Counter(cams.tolist())
        statistics.append({'identity':identity,'images':n,'camera_count':len(counts),
            'aerial_images':counts[0],'wearable_images':counts[2],'cctv_images':counts[3],
            'within_median':float(np.median(same)),'within_mean':float(same.mean()),'within_p95':float(np.percentile(same,95)),
            'camera_balanced_cross_view_mean':float(np.mean(cross)) if cross else None,
            'median_loo_own_centroid_distance':float(np.median(own)),
            'median_nearest_wrong_centroid_distance':float(np.median(negative)),
            'median_centroid_margin':float(np.median(negative-own)),
            'median_relative_centroid_margin':float(np.median((negative-own)/(negative+own+1e-12))),
            'own_centroid_closer_fraction':float(np.mean(own<negative)),
            'most_confusable_identity':str(ids[Counter(closest.tolist()).most_common(1)[0][0]])})
        if progress and (identity_index%100==0 or identity_index+1==len(ids)):
            progress(f'Cohesion/separation: {identity_index+1}/{len(ids)} identities')
    return statistics


def selected_indices(records,identities,max_per_identity=60):
    """Same deterministic camera-balanced, temporally spread images for plots."""
    chosen = []
    for identity in identities:
        cameras = sorted({r['camera'] for r in records if r['identity']==identity})
        quota = max(1,max_per_identity//len(cameras))
        for camera in cameras:
            available = [i for i,r in enumerate(records) if r['identity']==identity and r['camera']==camera]
            available.sort(key=lambda i:(records[i]['frame'],records[i]['split'],records[i]['path']))
            offsets = np.unique(np.linspace(0,len(available)-1,min(quota,len(available))).round().astype(int))
            chosen.extend(available[j] for j in offsets)
    return chosen


def paired_intervals(first,second,seed=42,iterations=2000):
    a = {r['identity']:r for r in first};b = {r['identity']:r for r in second}
    ids = sorted(set(a)&set(b));rng = np.random.default_rng(seed)
    result = {}
    for key in ('AP','rank1'):
        differences = np.asarray([a[i][key]-b[i][key] for i in ids])
        samples = differences[rng.integers(0,len(ids),(iterations,len(ids)))].mean(axis=1)
        result[key] = {'first_minus_second_pp':float(100*differences.mean()),
            'CI95_low_pp':float(100*np.percentile(samples,2.5)),
            'CI95_high_pp':float(100*np.percentile(samples,97.5)),'identities':len(ids)}
    return result
