import os
from datetime import date
from omegaconf import OmegaConf

def configure_model(vocab_size):

    cfg = OmegaConf.load("config_bpe.yaml")

    cfg.catskills = OmegaConf.create({
        'language': 'farsi',
        'challenge': 'openasr21',
        'stage': '../NIST',	  
        'date': str(date.today()),
        'experiment': '010',
        'model_base_class': 'EncDecCTCModelBPE',
        'vocab_size': vocab_size,
        'optimize': 'training_batch_wer',
        'train_pct': 0.9,
        'lowercase': 'no_lower_case',
        'max_epochs': 100,
        'tokenizer': 'spe',
    })

    cfg.model.tokenizer.type = 'bpe'

    cfg.exp_manager.checkpoint_callback_params.monitor = cfg.catskills.optimize

    cfg.exp_manager.exp_dir = f'../experiments/{cfg.catskills.language}/{cfg.catskills.date}_{cfg.catskills.experiment}'

    os.system(f"rm -rf {cfg.exp_manager.exp_dir}")
    os.system(f"mkdir -p {cfg.exp_manager.exp_dir}")

    cfg.exp_manager.name = f'{cfg.catskills.language}-{cfg.catskills.model_base_class}-{cfg.catskills.tokenizer}-{cfg.model.tokenizer.type}-{cfg.catskills.vocab_size}'

    cfg.catskills.config_fn = f'{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}.yaml'

    return cfg
