import nemo.collections.asr as nemo_asr
import pytorch_lightning as pl
from fixup_training_cfg import fixup_training_cfg
from create_trainer import create_trainer

def load_model_with_trainer(cfg):
    trainer = create_trainer(cfg)
    model = nemo_asr.models.EncDecCTCModelBPE(cfg=cfg.model, trainer=trainer)
    model._wer.log_prediction = True
    fixup_training_cfg(model)
    return model, trainer
