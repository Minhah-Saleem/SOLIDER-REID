"""Portable entry point for the two public-data SOLIDER training variants.

Training starts only with the explicit 'train' action, without --dry-run.
Evaluation uses the upstream test entry point and strict checkpoint loading.
"""
import argparse
from datetime import datetime, timedelta, timezone
import importlib
import json
import os
from pathlib import Path
import runpy
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'experiment'),str(ROOT)]
import sitecustomize  # compatibility aliases for the recorded timm version

VARIANTS={
    'small_market':('swin_small_market_reproduce.yml',751,768,'transformer_120.pth'),
    'base_market':('swin_base_market_reproduce.yml',751,1024,'solider_swin_base_market_only_epoch120.pth'),
}


def effective_config(args):
    from config import cfg
    config=cfg.clone()
    config.merge_from_file(str(ROOT/'configs/market'/VARIANTS[args.variant][0]))
    config.DATASETS.ROOT_DIR=str(args.data_root.resolve())
    if args.workers is not None:config.DATALOADER.NUM_WORKERS=args.workers
    if args.action=='train':
        teacher=args.teacher or ROOT/'weights'/('solider_luperson_swin_small_teacher_init.pth' if args.variant.startswith('small') else 'solider_luperson_swin_base_teacher_init.pth')
        config.MODEL.PRETRAIN_PATH=str(teacher.resolve())
    else:
        config.DATASETS.NAMES='market1501'
        config.MODEL.PRETRAIN_CHOICE='none';config.MODEL.PRETRAIN_PATH=''
        config.TEST.WEIGHT=str(args.weights.resolve()) if args.weights else ''
        config.TEST.RE_RANKING=args.reranking
    return config


def strict_evaluation(config_path,result_path,training_classes):
    import torch
    from checkpoint_utils import save_json,sha256,checkpoint_state
    from utils.metrics import R1_mAP_eval
    module=importlib.import_module('model.make_model')
    package=importlib.import_module('model')
    original_make=package.make_model
    def make_with_training_head(config,**kwargs):
        kwargs['num_class']=training_classes
        return original_make(config,**kwargs)
    package.make_model=make_with_training_head
    audit={}
    def strict_load(model,checkpoint):
        state=checkpoint_state(checkpoint)
        model.load_state_dict(state,strict=True)
        audit.update(strict=True,loaded_tensors=len(state),checkpoint_sha256=sha256(Path(checkpoint)))
    module.build_transformer.load_param=strict_load
    original=R1_mAP_eval.compute
    def capture(evaluator):
        result=original(evaluator)
        if not audit:raise RuntimeError('Checkpoint was not loaded strictly.')
        cmc,mean_ap=result[:2]
        save_json(result_path,{'mAP':float(mean_ap),'rank1':float(cmc[0]),'rank5':float(cmc[4]),
            'rank10':float(cmc[9]),'re_ranking':bool(evaluator.reranking),
            'num_query':evaluator.num_query,'num_gallery':len(evaluator.pids)-evaluator.num_query,
            'checkpoint_load_audit':audit,'config_file':str(config_path)})
        return result
    R1_mAP_eval.compute=capture
    sys.argv=[str(ROOT/'test.py'),'--config_file',str(config_path)]
    runpy.run_path(str(ROOT/'test.py'),run_name='__main__')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','evaluate'])
    parser.add_argument('--variant',choices=list(VARIANTS),required=True)
    parser.add_argument('--data-root',type=Path,default=ROOT/'data')
    parser.add_argument('--teacher',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--workers',type=int)
    parser.add_argument('--reranking',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.action=='evaluate' and not args.weights:parser.error('evaluate requires --weights')
    os.chdir(ROOT)
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'4')
    os.environ['PYTHONPATH']=os.pathsep.join([str(ROOT),str(ROOT/'experiment'),os.environ.get('PYTHONPATH','')])
    stamp=datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S')
    output=(args.output_dir or ROOT/'log'/f'{args.variant}_{args.action}_{stamp}').resolve()
    config=effective_config(args);config.OUTPUT_DIR=str(output)
    if args.dry_run:
        print(config.dump());print('DRY RUN: no training/evaluation started.');return
    required=Path(config.MODEL.PRETRAIN_PATH) if args.action=='train' else args.weights
    if not required.is_file():raise FileNotFoundError(required)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Choose a fresh --output-dir.')
    output.mkdir(parents=True,exist_ok=True)
    from checkpoint_utils import save_json,sha256
    config_path=output/'effective_config.yml'
    config_path.write_text(re.sub(r'(?m)^  DEVICE_ID:.*$', '  DEVICE_ID: (' + repr(config.MODEL.DEVICE_ID) + ')', config.dump()), encoding='utf-8')
    save_json(output/'run_manifest.json',{'action':args.action,'variant':args.variant,
        'input_checkpoint_sha256':sha256(required),'config_file':str(config_path),
        'source_entrypoint':'train.py' if args.action=='train' else 'test.py'})
    if args.action=='train':
        subprocess.run([sys.executable,'-u',str(ROOT/'train.py'),'--config_file',str(config_path)],cwd=ROOT,check=True)
        checkpoint=output/'transformer_120.pth';final=output/VARIANTS[args.variant][3]
        if not checkpoint.is_file():raise FileNotFoundError('Training ended without epoch-120 checkpoint.')
        if checkpoint!=final:checkpoint.rename(final)
        print('Checkpoint: '+str(final))
    else:strict_evaluation(config_path,output/'metrics.json',VARIANTS[args.variant][1])


if __name__=='__main__':main()
