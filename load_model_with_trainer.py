import nemo.collections.asr as nemo_asr
import pytorch_lightning as pl

def load_model_with_trainer(cfg):

    trainer = pl.Trainer(gpus=1, max_epochs=cfg.catskills.max_epochs, amp_level='O1', precision=16)
    model = nemo_asr.models.EncDecCTCModelBPE(cfg=cfg.model, trainer=trainer)
    model._wer.log_prediction = True
    return model, trainer
