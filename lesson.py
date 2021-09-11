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

def lesson(lesson_plan, n):
    torch.autograd.set_detect_anomaly(True) 
    L = OmegaConf.load(lesson_plan)
    language = L.manifest.language
    fn = glob(f'../experiments/{language}/*/{language}-EncDecCTCModelBPE-spe-bpe-1024-lesson_{n}.yaml')[0]
    print('loading', fn)
    L.lesson = n+1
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

    model, trainer = reload_model_with_trainer(cfg)

    with open_dict(model.cfg):
        model.cfg.train_ds.batch_size = L.batch_size
        model.cfg.test_ds.batch_size = L.batch_size
        model.cfg.validation_ds.batch_size = L.batch_size
        model.cfg.train_ds.max_duration = L.manifest.max_duration
        model.cfg.optim = L.optim
        
    trainer.max_epochs = L.max_epochs
    
    print("MODEL")
    praml(model.cfg.optim)
    praml(model.cfg.train_ds)
    
    model._wer.log_prediction = L.log_prediction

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

if __name__=="__main__":
    import sys
    lesson_plan = f'{sys.argv[1]}.yaml'
    n = int(sys.argv[2])
    print('starting plan', lesson_plan, 'from prior lesson', n)
    lesson(lesson_plan, n)
    print("next lesson", n+1)
