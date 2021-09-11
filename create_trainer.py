import pytorch_lightning as pl
from nemo.collections.common.callbacks import LogEpochTimeCallback

def create_trainer(cfg):
    cfg.exp_manager.checkpoint_callback_params.monitor = 'val_wer'
    trainer = pl.Trainer(gpus=1,
                         max_epochs=cfg.catskills.max_epochs)
#                         amp_level='O1',  precision=16)
    return trainer
