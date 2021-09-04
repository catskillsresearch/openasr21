#!/usr/bin/env python
# coding: utf-8

# In[ ]:


data_dir = "."


# In[ ]:


import os, io, json, sqlite3, librosa, itertools
import pandas as pd
from glob import glob
import pandas as pd
import numpy as np
import matplotlib.pylab as plt
from random import shuffle
from omegaconf import OmegaConf, open_dict


# In[ ]:


import nemo
import nemo.collections.asr as nemo_asr


# In[ ]:


def jsave(fn, js):
    with open(fn, 'w', encoding='utf-8') as f:
        json.dump(js, f, indent=4)


# In[ ]:


def jsaverows(fn, js):
    with open(fn, 'w', encoding='utf-8') as f:
        for row in js:
            json.dump(row, f)
            f.write('\n')


# In[ ]:


def adapt_array(arr):
    """
    http://stackoverflow.com/a/31312102/190597 (SoulNibbler)
    """
    out = io.BytesIO()
    np.save(out, arr)
    out.seek(0)
    return sqlite3.Binary(out.read())

def convert_array(text):
    out = io.BytesIO(text)
    out.seek(0)
    return np.load(out)


# Converts np.array to TEXT when inserting
sqlite3.register_adapter(np.ndarray, adapt_array)

# Converts TEXT to np.array when selecting
sqlite3.register_converter("arraytodb", convert_array)

dbfn = '../openasr21.db'
conn = sqlite3.connect(dbfn, detect_types=sqlite3.PARSE_DECLTYPES)
c=conn.cursor()


# In[ ]:


language='farsi'
challenge='openasr21'
stage='../NIST'
phase='build'


# In[ ]:


manifest=pd.read_sql("select recording, start, finish, n_seconds, txt from corpus where language='farsi' and txt != ''", conn)


# In[ ]:


lengths=np.array(sorted(manifest.n_seconds.values))


# In[ ]:


pct995=lengths[int(0.995*lengths.shape[0])]


# In[ ]:


pct995


# In[ ]:


manifest.n_seconds.hist(bins=100)
plt.xlim(0,pct995);
plt.title(f"99.5% = {pct995} seconds");


# In[ ]:


m1=manifest[manifest.n_seconds < pct995]


# Here's an example of what one line in a NeMo-compatible manifest might look like:
# ```
# {"audio_filepath": "path/to/audio.wav", "duration": 3.45, "text": "this is a nemo tutorial"}
# ```

# In[ ]:


manifest_js = [{
    'audio_filepath': f'../NIST/{challenge}_{language}/build/wav_split/{sample.recording}_{sample.start}_{sample.finish}.wav', 
    'duration': sample.n_seconds, 
    'text': sample.txt}
    for _, sample in m1.iterrows()]


# In[ ]:


tokenizer_manifest_js = [{
    'audio_filepath': f'../NIST/{challenge}_{language}/build/wav_split/{sample.recording}_{sample.start}_{sample.finish}.wav', 
    'duration': sample.n_seconds, 
    'text': sample.txt}
    for _, sample in m1.iterrows()
    if len(sample.txt) > 0]


# In[ ]:


shuffle(manifest_js)


# In[ ]:


n_manifest = len(manifest_js)


# In[ ]:


experiment_dir = f'../experiments/{language}/2012-08-31_001'


# In[ ]:


os.makedirs(experiment_dir, exist_ok = True)


# In[ ]:


manifest_fn = f'{experiment_dir}/manifest.json'


# In[ ]:


tokenizer_manifest_fn = f'{experiment_dir}/tokenizer_manifest.json'


# In[ ]:


jsaverows(manifest_fn, manifest_js)


# In[ ]:


jsaverows(tokenizer_manifest_fn, tokenizer_manifest_js)


# In[ ]:

n_manifest = len(manifest_js)

train_pct = 0.9


# In[ ]:


n_train = int(train_pct * n_manifest)
n_train


# In[ ]:


train_manifest_js = manifest_js[0:n_train]
test_manifest_js = manifest_js[n_train:]


# In[ ]:


train_manifest_fn = f'{experiment_dir}/train_manifest.json'
test_manifest_fn = f'{experiment_dir}/test_manifest.json'


# In[ ]:


jsaverows(train_manifest_fn, train_manifest_js)
jsaverows(test_manifest_fn, test_manifest_js)


# In[ ]:


descr_fn = f'{experiment_dir}/experiment.json'


# In[ ]:


cfg = {
    'pattern': 'ASR_with_Subword_Tokenization',
    'model': 'Citrinet',
    'decoder': 'greedy CTC decoder',
    'language': language,
    'train_ratio': train_pct,
    'test_ratio': 1-train_pct,
    'this_fn': descr_fn,
    'experiment_dir': experiment_dir,
    'n_manifest': len(manifest_js),
    'n_train': len(train_manifest_js),
    'n_test': len(test_manifest_js),
    'manifest_fn': manifest_fn,
    'train_manifest_fn': train_manifest_fn,
    'test_manifest_fn': test_manifest_fn,
    'tokenizer': 'spe',
    'vocab_size': 300,
    'spe_type': 'bpe',
    'lowercase': 'no_lower_case',
    'max_epochs': 100,
    'model_fn': f"{experiment_dir}/first_model.nemo"}


# In[ ]:


jsave(descr_fn, cfg)


# In[ ]:


get_ipython().system('cat $descr_fn')


# In[ ]:


cmd = f"""python process_asr_text_tokenizer.py  --manifest="{tokenizer_manifest_fn}"  --data_root="{experiment_dir}"  --vocab_size={cfg['vocab_size']}  --tokenizer="{cfg['tokenizer']}"  --{cfg['lowercase']}  --spe_type="{cfg['spe_type']}"  --log"""


# In[ ]:


get_ipython().system('rm -rf $experiment_dir/tokenizer_*_*_*')


# In[ ]:


get_ipython().system('rm -rf $experiment_dir/text_corpus')


# In[ ]:


cmd


# In[ ]:


get_ipython().system('$cmd')


# In[ ]:


params = OmegaConf.load("config_bpe.yaml")


# In[ ]:


params.model.train_ds.max_duration=float(pct995)


# In[ ]:


params.model.tokenizer.dir = f"{experiment_dir}/tokenizer_{cfg['tokenizer']}_{cfg['spe_type']}_v{cfg['vocab_size']}/"


# In[ ]:


get_ipython().system('ls $params.model.tokenizer.dir')


# In[ ]:


params.model.tokenizer.type = cfg['spe_type']


# In[ ]:


params.model.train_ds.batch_size=48


# In[ ]:


print(OmegaConf.to_yaml(params))


# ### Training with PyTorch Lightning
# 
# NeMo models and modules can be used in any PyTorch code where torch.nn.Module is expected.
# 
# However, NeMo's models are based on [PytorchLightning's](https://github.com/PyTorchLightning/pytorch-lightning) LightningModule and we recommend you use PytorchLightning for training and fine-tuning as it makes using mixed precision and distributed training very easy. So to start, let's create Trainer instance for training on GPU for 50 epochs

# In[ ]:


# Update paths to dataset
params.model.train_ds.manifest_filepath = cfg['train_manifest_fn']
params.model.validation_ds.manifest_filepath = cfg['test_manifest_fn']


# In[ ]:


params.model.train_ds.manifest_filepath


# Note the subtle difference in the model that we instantiate - `EncDecCTCModelBPE` instead of `EncDecCTCModel`. 
# 
# `EncDecCTCModelBPE` is nearly identical to `EncDecCTCModel` (it is in fact a subclass!) that simply adds support for subword tokenization.

# In[ ]:


first_asr_model = nemo_asr.models.EncDecCTCModelBPE(cfg=params.model, trainer=trainer)


# ### Training: Monitoring Progress
# We can  now start Tensorboard to see how training went. Recall that WER stands for Word Error Rate and so the lower it is, the better.

# In[ ]:


get_ipython().system('/bin/rm -rf lightning_logs/*')


# With that, we can start training with just one line!

# Save the model easily along with the tokenizer using `save_to`. 
# 
# Later, we use `restore_from` to restore the model, it will also reinitialize the tokenizer !

# In[ ]:


first_asr_model.save_to(cfg['model_fn'])


# In[ ]:


get_ipython().system('ls -l $experiment_dir')


# ## Inference
# 
# Let's have a quick look at how one could run inference with NeMo's ASR model.
# 
# First, ``EncDecCTCModelBPE`` and its subclasses contain a handy ``transcribe`` method which can be used to simply obtain audio files' transcriptions. It also has batch_size argument to improve performance.

# In[ ]:


[x['audio_filepath'] for x in manifest_js[0:5]]


# In[ ]:


print(first_asr_model.transcribe(paths2audio_files=[x['audio_filepath'] for x in manifest_js[0:5]], batch_size=4))


# Below is an example of a simple inference loop in pure PyTorch. It also shows how one can compute Word Error Rate (WER) metric between predictions and references.

# In[ ]:


# Bigger batch-size = bigger throughput
params['model']['validation_ds']['batch_size'] = 16

# Setup the test data loader and make sure the model is on GPU
first_asr_model.setup_test_data(test_data_config=params['model']['validation_ds'])
first_asr_model.cuda()
first_asr_model.eval()

# We remove some preprocessing artifacts which benefit training
first_asr_model.preprocessor.featurizer.pad_to = 0
first_asr_model.preprocessor.featurizer.dither = 0.0

# We will be computing Word Error Rate (WER) metric between our hypothesis and predictions.
# WER is computed as numerator/denominator.
# We'll gather all the test batches' numerators and denominators.
wer_nums = []
wer_denoms = []

# Loop over all test batches.
# Iterating over the model's `test_dataloader` will give us:
# (audio_signal, audio_signal_length, transcript_tokens, transcript_length)
# See the AudioToCharDataset for more details.
for test_batch in first_asr_model.test_dataloader():
        test_batch = [x.cuda() for x in test_batch]
        targets = test_batch[2]
        targets_lengths = test_batch[3]        
        log_probs, encoded_len, greedy_predictions = first_asr_model(
            input_signal=test_batch[0], input_signal_length=test_batch[1]
        )
        # Notice the model has a helper object to compute WER
        first_asr_model._wer.update(greedy_predictions, targets, targets_lengths)
        _, wer_num, wer_denom = first_asr_model._wer.compute()
        wer_nums.append(wer_num.detach().cpu().numpy())
        wer_denoms.append(wer_denom.detach().cpu().numpy())

# We need to sum all numerators and denominators first. Then divide.
print(f"WER = {sum(wer_nums)/sum(wer_denoms)}")


# This WER is not particularly impressive and could be significantly improved. You could train longer (try 100 epochs) to get a better number.
