import pytorch_lightning as pl
from nemo.collections.common.callbacks import LogEpochTimeCallback
from praml import praml
def create_trainer(cfg, L):
    cfg.exp_manager.checkpoint_callback_params.monitor = 'val_wer'
    if L.use_16_bit:
        trainer = pl.Trainer(gpus=1,
                         max_epochs=cfg.catskills.max_epochs,
                         amp_level='01',
                         precision=16)
    else:
        trainer = pl.Trainer(gpus=1,
                         max_epochs=cfg.catskills.max_epochs)

    return trainer
