import copy
import numpy as np
from torch.utils.data import DataLoader
from AudioDataLayer import AudioDataLayer
from offline_inference import offline_inference

def voice_activity_detect(_vad_model, wave_file, threshold=0.4, STEP=0.01, WINDOW_SIZE=0.05):
    cfg = copy.deepcopy(_vad_model._cfg)	# Make a copy of the full config
    _vad_model.preprocessor = _vad_model.from_config_dict(cfg.preprocessor)
    _vad_model.eval();	# Set model to inference mode
    _vad_model = _vad_model.to(_vad_model.device)
    _data_layer = AudioDataLayer(sample_rate=cfg.train_ds.sample_rate)
    _data_loader = DataLoader(_data_layer, batch_size=1, collate_fn=_data_layer.collate_fn)
    preds, proba_b, proba_s = offline_inference(_data_layer, _data_loader, _vad_model, cfg, wave_file, STEP, WINDOW_SIZE, threshold)
    pred = np.array([1 if p > threshold else 0 for p in proba_s])
    time_grid = np.arange(pred.shape[0])*STEP
    return time_grid, pred
