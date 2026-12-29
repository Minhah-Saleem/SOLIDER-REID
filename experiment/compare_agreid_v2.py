"""Compare frozen SOLIDER checkpoints on the 808-identity AG-ReID.v2 test set.

Default pair: local-market vs official-market. Never trains or uses train_all pixels.
Features are cached per checkpoint and dataset; interrupted extraction is resumable.
"""
import argparse
from datetime import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import sitecustomize
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms

from agreid_v2_data import scan
from checkpoint_utils import cache_valid,build_model,cache_checkpoint,feature_tensor,save_json,sha256

DATASET = ROOT / 'data/AG-ReID.v2'
SPECS = {
    'local_market':{'name':'Local-Market','path':ROOT/'weights/new_trained/transformer_120.pth',
                    'weight_cache':'paired_ours'},
    'official_market':{'name':'Official-Market','path':ROOT/'weights/official_swin_small_market.pth',
                       'weight_cache':'paired_official'}}


class ImageRows(Dataset):
    def __init__(self,records,transform,start=0):
        self.records,self.transform,self.start = records,transform,start
    def __len__(self):return len(self.records)-self.start
    def __getitem__(self,index):
        index += self.start
        record = self.records[index]
        path = Path(record['path'])
        info = path.stat()
        if (info.st_size,info.st_mtime_ns)!=(record['bytes'],record['mtime_ns']):
            raise ValueError(f'Dataset image changed during extraction: {path}')
        with Image.open(path) as source:
            image = source.convert('RGB')
            width,height = image.size
            tensor = self.transform(image)
        return index,tensor,height,width


def feature_signature():
    files = ['configs/market/swin_small.yml','model/make_model.py',
             'model/backbones/swin_transformer.py','experiment/checkpoint_utils.py']
    payload = {'files':{name:sha256(ROOT/name) for name in files},'torch':torch.__version__,
        'loader_and_extraction_code':hashlib.sha256((inspect.getsource(ImageRows)+inspect.getsource(extract)).encode()).hexdigest(),
        'pipeline':'RGB, torchvision Resize native 384x128, mean/std=.5, pre-BN, semantic=.2, unit features, FP32, TF32=False'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),payload





def extract(model_id,checkpoint,digest,cache,records,args,signature):
    cache.mkdir(parents=True,exist_ok=True)
    status_path = cache/'status.json'
    state = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
    if state.get('complete') and not cache_valid(cache,records):
        raise ValueError('Completed feature cache failed validation; choose a new --cache-root')
    if state and (state['checkpoint_sha256']!=digest or state['inference_signature']!=signature):
        raise ValueError('Feature cache provenance mismatch; refuse to append')
    start = int(state.get('completed_rows',0))
    if not 0<=start<=len(records):raise ValueError('Invalid feature-cache row count')
    if start and not all((cache/name).exists() for name in ('features.npy','raw_norms.npy','image_sizes.npy')):
        raise ValueError('Incomplete cache files; select a new --cache-root')
    print(f'{SPECS[model_id]["name"]}: extracting {len(records)-start} images; cached {start}',flush=True)
    model,config,profile = build_model(checkpoint,ROOT/'data')
    if profile['input_height_width']!=[384,128] or profile['neck_feature']!='before':
        raise ValueError('Unexpected SOLIDER inference profile')
    model.to(args.device).eval()
    transform = transforms.Compose([transforms.Resize(config.INPUT.SIZE_TEST),transforms.ToTensor(),
                                    transforms.Normalize(config.INPUT.PIXEL_MEAN,config.INPUT.PIXEL_STD)])
    mode = 'r+' if start else 'w+'
    features = np.lib.format.open_memmap(cache/'features.npy',mode=mode,dtype=np.float32,shape=(len(records),768))
    norms = np.lib.format.open_memmap(cache/'raw_norms.npy',mode=mode,dtype=np.float32,shape=(len(records),))
    sizes = np.lib.format.open_memmap(cache/'image_sizes.npy',mode=mode,dtype=np.int32,shape=(len(records),2))
    state = {**state,'checkpoint_sha256':digest,'inference_signature':signature,'model_id':model_id,
             'completed_rows':start,'complete':False,'profile':profile,'dataset_rows':len(records)}
    save_json(status_path,state)
    loader = DataLoader(ImageRows(records,transform,start),batch_size=args.batch_size,shuffle=False,
        num_workers=args.workers,pin_memory=True,persistent_workers=False)
    committed = start
    try:
        with torch.inference_mode():
            for iteration,(indices,images,heights,widths) in enumerate(loader):
                raw = feature_tensor(model(images.to(args.device,non_blocking=True))).float()
                raw_norm = torch.linalg.vector_norm(raw,dim=1)
                if not torch.isfinite(raw).all() or (raw_norm<=1e-12).any():
                    raise ValueError('Nonfinite or zero model features; extraction stopped')
                unit = torch.nn.functional.normalize(raw,dim=1).cpu().numpy()
                first,last = int(indices[0]),int(indices[-1])+1
                features[first:last] = unit
                norms[first:last] = raw_norm.cpu().numpy()
                sizes[first:last,0] = heights.numpy();sizes[first:last,1] = widths.numpy()
                committed = last
                if iteration%20==0 or last==len(records):
                    features.flush();norms.flush();sizes.flush()
                    state['completed_rows'] = committed
                    save_json(status_path,state)
                    print(f'  {SPECS[model_id]["name"]}: {committed}/{len(records)}',flush=True)
        state.update(completed_rows=len(records),complete=True)
    finally:
        features.flush();norms.flush();sizes.flush()
        # Only completed paired metadata rows are committed on interruption.
        state['completed_rows'] = committed
        save_json(status_path,state)
        del features,norms,sizes,model,loader
        torch.cuda.empty_cache()
    return profile


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['inspect','run','resume','report'])
    parser.add_argument('--data-root',type=Path,default=DATASET)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-root',type=Path,default=ROOT/'log/agreid_v2_feature_cache')
    parser.add_argument('--models',nargs=2,choices=list(SPECS),default=['local_market','official_market'])
    parser.add_argument('--local-weights',type=Path,default=SPECS['local_market']['path'])
    parser.add_argument('--official-weights',type=Path,default=SPECS['official_market']['path'])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--score-block-size',type=int,default=32)
    parser.add_argument('--top-k',type=int,default=10)
    parser.add_argument('--plot-identities',type=int,default=5)
    parser.add_argument('--plot-images-per-identity',type=int,default=60)
    parser.add_argument('--no-tsne',action='store_true')
    parser.add_argument('--limit-identities',type=int,help='Validation subset only; omit for benchmark results')
    parser.add_argument('--limit-per-camera',type=int,help='Validation subset per identity/camera/split; omit for benchmark')
    args = parser.parse_args()
    if args.action in ('resume','report'):
        if not args.output_dir:parser.error('resume/report require --output-dir')
        return args
    if args.models[0]==args.models[1]:parser.error('Choose two different model names')
    if min(args.batch_size,args.score_block_size,args.top_k,args.plot_identities,args.plot_images_per_identity)<1 or args.workers<0:
        parser.error('Batch/block/plot limits must be positive; workers must be nonnegative')
    if args.limit_identities is not None and args.limit_identities<2:parser.error('At least two identities are required')
    if args.limit_per_camera is not None and args.limit_per_camera<1:parser.error('Invalid per-camera limit')
    return args


def restore(output):
    manifest = json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    args = argparse.Namespace(**manifest['arguments'])
    for key in ('data_root','output_dir','cache_root','local_weights','official_weights'):
        if getattr(args,key,None) is not None:setattr(args,key,Path(getattr(args,key)))
    args.output_dir = output
    return args,manifest


def main():
    cli = parse_args()
    os.chdir(ROOT)
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8')
    from agreid_v2_report import make_report
    if cli.action=='report':
        make_report(cli.output_dir.resolve())
        return
    resume = cli.action=='resume'
    args,manifest = restore(cli.output_dir.resolve()) if resume else (cli,None)
    started = time.perf_counter()
    records,summary = scan(args.data_root,args.limit_identities,args.limit_per_camera)
    print(json.dumps(summary,indent=2),flush=True)
    paths = {'local_market':args.local_weights,'official_market':args.official_weights}
    for model in args.models:
        if not paths[model].is_file():raise FileNotFoundError(paths[model])
    if cli.action=='inspect':
        print('Paths and labels verified; no inference/training started.',flush=True)
        return
    if not summary['validation_subset'] and (summary['test_identities'],summary['query_images'],summary['gallery_images'])!=(808,8499,40473):
        raise ValueError('Unexpected AG-ReID.v2 split counts; inspect before reporting benchmark results')
    output = (args.output_dir or ROOT/'log'/('agreid_v2_'+args.models[0]+'_vs_'+args.models[1]+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a fresh --output-dir, or resume the existing run')
    output.mkdir(parents=True,exist_ok=True)
    if resume and manifest['dataset']['fingerprint']!=summary['fingerprint']:
        raise ValueError('Dataset metadata changed; refuse to mix cached features')
    if not resume:
        manifest = {'created_at':datetime.now().astimezone().isoformat(),
            'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'dataset':summary,'models':{},'protocol':'AG-ReID.v2 aerial->ground and ground->aerial, frozen Market-trained models, no RK/cutoff',
            'references':['https://github.com/huynguyen792/AG-ReID.v2','https://agreid23.github.io/',
                          'https://github.com/agreid23/AG-ReID/blob/master/fastreid/data/datasets/agreid.py']}
        save_json(output/'manifest.json',manifest)
        save_json(output/'dataset_manifest.json',records)
    signature,details = feature_signature()
    for model_id in args.models:
        checkpoint,digest = cache_checkpoint(paths[model_id],SPECS[model_id]['weight_cache'])
        if resume and manifest['models'].get(model_id,{}).get('sha256',digest)!=digest:
            raise ValueError('Checkpoint changed during resume')
        cache = args.cache_root/summary['fingerprint'][:20]/(model_id+'_'+digest[:12]+'_'+signature[:12])
        if cache_valid(cache,records):
            print('Reusing completed feature cache: '+SPECS[model_id]['name'],flush=True)
            profile = json.loads((cache/'status.json').read_text(encoding='utf-8'))['profile']
        else:
            if not args.device.startswith('cuda') or not torch.cuda.is_available():
                raise RuntimeError('CUDA is required to extract missing features')
            torch.cuda.set_device(torch.device(args.device));torch.set_num_threads(4)
            torch.backends.cuda.matmul.allow_tf32 = False;torch.backends.cudnn.allow_tf32 = False
            profile = extract(model_id,checkpoint,digest,cache,records,args,signature)
        manifest['models'][model_id] = {'name':SPECS[model_id]['name'],'source':str(paths[model_id]),
            'sha256':digest,'cache':str(cache.resolve()),'profile':profile,'inference_signature':signature,
            'inference_signature_inputs':details}
        save_json(output/'manifest.json',manifest)
    if manifest['models'][args.models[0]]['sha256']==manifest['models'][args.models[1]]['sha256']:
        raise ValueError('Selected checkpoints are identical')
    make_report(output)
    save_json(output/'execution_status.json',{'status':'complete','elapsed_seconds':time.perf_counter()-started})
    pointer = ROOT/'experiment/artifacts/latest_agreid_v2_comparison.txt'
    pointer.parent.mkdir(parents=True,exist_ok=True);pointer.write_text(str(output),encoding='utf-8')
    print(f'Complete: {output}\nOpen index.html and SUMMARY.md.',flush=True)


if __name__=='__main__':
    main()
