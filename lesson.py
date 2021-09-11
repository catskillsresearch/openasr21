#!/home/catskills/anaconda3/envs/nemo/bin/python

from omegaconf import OmegaConf, open_dict
from reload_model_with_trainer import reload_model_with_trainer
from training_manifest import training_manifest
from praml import praml
from save_config import save_config
from evaluate_wer import evaluate_wer
import warnings
warnings.filterwarnings('ignore')
from glob import glob
import torch
import pandas as pd
from db import db

def lesson(lesson_plan, best_epoch, next_epoch):
    torch.autograd.set_detect_anomaly(True) 
    L = OmegaConf.load(lesson_plan)
    language = L.manifest.language
    fn = glob(f'../experiments/{language}/*/{language}-EncDecCTCModelBPE-spe-bpe-1024-lesson_{best_epoch}.yaml')[0]
    print('loading', fn)
    L.lesson = next_epoch
    cfg = OmegaConf.load(fn)

    with open_dict(cfg):
        cfg.model.train_ds.batch_size = L.batch_size
        cfg.model.train_ds.batch_size = L.batch_size
        cfg.model.validation_ds.batch_size = L.batch_size
        cfg.model.train_ds.max_duration = L.manifest.max_duration
        cfg.model.optim = L.optim
        
    try:
        del cfg.model.spec_augment
    except:
        pass

    cfg = training_manifest(cfg, L.manifest)

    model, trainer = reload_model_with_trainer(cfg, L)

    trainer.fit(model)

    root = f"{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}-lesson_{L.lesson}"
    cfg.catskills.config_fn = f"{root}.yaml"
    cfg.catskills.model_fn = f"{root}.nemo"
    model.save_to(cfg.catskills.model_fn)
    print("saved", cfg.catskills.model_fn)

    cfg.model.train_ds.batch_size = int(L.batch_size/2)
    cfg.model.validation_ds.batch_size = int(L.batch_size/2)
    
    print("CFG")
    praml(cfg.model.train_ds)

    with open_dict(L):
        L.validation_wer = float(evaluate_wer(model, cfg.model.validation_ds))
        L.train_wer = float(evaluate_wer(model, cfg.model.train_ds))

    with open_dict(cfg.catskills):
        cfg.catskills.lesson = L

    cfg.model.train_ds.batch_size = L.batch_size
    cfg.model.validation_ds.batch_size = L.batch_size

    save_config(cfg)
    
    praml(L)

    conn = db()
    S = [(L.lesson, L.validation_wer, L.train_wer, L.manifest.min_duration, L.manifest.max_duration, best_epoch)]
    experiment = pd.DataFrame(S, columns=['lesson', 'validation_wer', 'train_wer',
                                          'min_duration', 'max_duration', 'from_lesson'])
    experiment.to_sql(name='experiment', con=conn,
                  if_exists='append', 
                  index = False, 
                  dtype={'lesson': 'integer',
                         'validation_wer': 'real',
                         'train_wer': 'real',
                         'min_duration': 'real', 
                         'max_duration': 'real',
                         'best_epoch': 'integer' })

if __name__=="__main__":
    import sys
    print("AAGH", sys.argv)
    lesson_plan = f'{sys.argv[1]}.yaml'
    best_epoch = int(sys.argv[2])
    next_epoch = int(sys.argv[3])
    lesson(lesson_plan, best_epoch, next_epoch)

