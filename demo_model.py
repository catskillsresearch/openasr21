import copy
from torch.utils.data import DataLoader
from AudioDataLayer import AudioDataLayer
from FrameVAD import FrameVAD
from offline_inference import offline_inference
import mute_alsa

def demo_model(demo, _vad_model, wave_file,
               threshold=0.4,
               STEP_LIST =        [0.01,0.01,0.01,0.01],
               WINDOW_SIZE_LIST = [0.05,0.1, 0.15,0.20]):
    demo.cfg = copy.deepcopy(_vad_model._cfg)	# Make a copy of the full config
    _vad_model.preprocessor = _vad_model.from_config_dict(demo.cfg.preprocessor)
    _vad_model.eval();	# Set model to inference mode
    _vad_model = _vad_model.to(_vad_model.device)
    _data_layer = AudioDataLayer(sample_rate=demo.cfg.train_ds.sample_rate)
    _data_loader = DataLoader(_data_layer, batch_size=1, collate_fn=_data_layer.collate_fn)
    results = []
    for STEP, WINDOW_SIZE in zip(STEP_LIST, WINDOW_SIZE_LIST, ):
        print(f'====== STEP is {STEP}s, WINDOW_SIZE is {WINDOW_SIZE}s ====== ')
        preds, proba_b, proba_s = offline_inference(_data_layer, _data_loader, _vad_model, demo, wave_file, STEP, WINDOW_SIZE, threshold)
        results.append([STEP, WINDOW_SIZE, preds, proba_b, proba_s])
    return results
