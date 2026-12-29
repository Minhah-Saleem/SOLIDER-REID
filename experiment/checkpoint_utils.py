"""Checkpoint helpers for public Market-1501 experiments."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid
import warnings
ROOT = Path(__file__).resolve().parents[1]

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

def save_json(path,data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(data,indent=2,ensure_ascii=False)
    # Separate writers must not share one .tmp name. SMB/Windows readers can
    # briefly deny rename/delete access even while the target is writable.
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    delays = (.1,.25,.5,1.,2.)
    def retry(operation):
        for attempt in range(len(delays)+1):
            try:
                return operation()
            except OSError as error:
                transient = isinstance(error,PermissionError) or getattr(error,'winerror',None) in (5,32,33,59,64,121)
                if not transient or attempt==len(delays):
                    raise
                time.sleep(delays[attempt])
    retry(lambda:temp.write_text(payload,encoding='utf-8'))
    try:
        retry(lambda:temp.replace(path))
    except PermissionError:
        # Some SMB servers disallow replacement while permitting file writes.
        # Retain the complete staged JSON if this fallback also fails.
        retry(lambda:path.write_text(payload,encoding='utf-8'))
        warnings.warn(f'Atomic replacement denied for {path.name}; saved with a direct write.',RuntimeWarning)
        try:
            temp.unlink()
        except OSError:
            pass

def checkpoint_state(path):
    import torch
    state = torch.load(path,map_location='cpu',weights_only=True)
    for key in ('state_dict','model'):
        if isinstance(state,dict) and key in state and isinstance(state[key],dict):
            state = state[key]
    if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
        raise ValueError(f'Expected a fine-tuned state dictionary, not a pretraining checkpoint: {path}')
    return {key.removeprefix('module.'):value for key,value in state.items()}

def cache_checkpoint(source,model_id):
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    print(f'Checking checkpoint: {source.name}',flush=True)
    source_hash = sha256(source)
    cache = ROOT / 'weights/market_comparison' / f'{model_id}_{source_hash[:12]}.pth'
    cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists() or sha256(cache) != source_hash:
        temp = cache.with_suffix('.pth.partial')
        shutil.copyfile(source,temp)
        if sha256(temp) != source_hash:
            raise RuntimeError(f'Checkpoint copy verification failed: {source}')
        temp.replace(cache)
    return cache,source_hash

def feature_tensor(output):
    return output[0] if isinstance(output,(tuple,list)) else output

def build_model(path, data_root):
    from config import cfg
    from model import make_model
    state = checkpoint_state(path)
    config = cfg.clone()
    profile = ROOT / 'configs/market/swin_small.yml'
    config.merge_from_file(str(profile))
    config.MODEL.PRETRAIN_CHOICE = 'none'
    config.MODEL.PRETRAIN_PATH = ''
    config.MODEL.SEMANTIC_WEIGHT = 0.2
    config.DATASETS.NAMES = 'market1501'
    config.DATASETS.ROOT_DIR = str(data_root)
    config.TEST.NECK_FEAT = 'before'
    config.TEST.FEAT_NORM = 'yes'
    if list(config.INPUT.PIXEL_MEAN) != [.5,.5,.5] or list(config.INPUT.PIXEL_STD) != [.5,.5,.5]:
        raise ValueError('Unexpected normalization')
    if 'base.patch_embed.projection.weight' not in state or tuple(state['classifier.weight'].shape) != (751,768):
        raise ValueError('Expected a fine-tuned Market-1501 Swin-Small checkpoint')
    model = make_model(config, num_class=751, camera_num=6, view_num=1, semantic_weight=0.2)
    model.load_state_dict(state, strict=True)
    model.eval()
    description = {'architecture':'SOLIDER Swin-Small','input_height_width':list(config.INPUT.SIZE_TEST),
        'mean':list(config.INPUT.PIXEL_MEAN),'std':list(config.INPUT.PIXEL_STD),
        'neck_feature':config.TEST.NECK_FEAT,'feature_l2_normalized_for_scoring':True,
        'classifier_outputs':751,'loaded_tensors':len(state),'load_strict':True,'profile':str(profile),
        'profile_sha256':sha256(profile),'precision':'float32, autocast disabled','config':config.dump()}
    return model, config, description


def cache_valid(cache,records):
    import numpy as np
    status_path = cache/'status.json'
    if not status_path.exists():return False
    try:
        status = json.loads(status_path.read_text(encoding='utf-8'))
        if status.get('completed_rows')!=len(records) or not status.get('complete'):
            return False
        for name,shape in [('features.npy',(len(records),768)),('raw_norms.npy',(len(records),)),
                           ('image_sizes.npy',(len(records),2))]:
            values = np.load(cache/name,mmap_mode='r',allow_pickle=False)
            if values.shape!=shape or not np.isfinite(values).all():return False
        return True
    except (OSError,ValueError,KeyError):return False
