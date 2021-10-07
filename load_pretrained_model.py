import nemo.collections.asr as nemo_asr
from glob import glob

def load_pretrained_model(C, model, device=0):
    search_dir=f'../experiments/{C.language}/2021-09-04_010/*{model}.nemo'
    models=list(sorted(glob(search_dir)))
    if len(models):
        last_fn=models[-1]
        model = nemo_asr.models.EncDecCTCModel.restore_from(last_fn)
        print('loaded', last_fn)
        return model.cuda(device=device)
    else:
        print("NO MODELS IN", search_dir)
        quit()

if __name__=="__main__":
    from Cfg import Cfg
    model = 6168
    C = Cfg('NIST', 16000, 'farsi', 'dev', model)
    model = load_pretrained_model(C, model)
    if not model:
        print("ERROR: no model")
