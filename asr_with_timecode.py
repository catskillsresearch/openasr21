#!/home/catskills/anaconda3/envs/nemo/bin/python

import quiet_nemo
import nemo, os, librosa
import nemo.collections.asr as nemo_asr
import numpy as np
from get_prediction import get_prediction
from nemo.collections.asr.metrics.wer import word_error_rate
import pandas as pd

# Please be quiet
from tqdm.auto import tqdm
from functools import partialmethod
tqdm.__init__ = partialmethod(tqdm.__init__, disable=True)

def asr_with_timecode(asr_model, AUDIO_FILENAME, stm_dir, shipping_dir, phase):

    recording = AUDIO_FILENAME.split('/')[-1][0:-4]
    print("recording", recording)

    rec=recording.replace('_inLine', '').replace('_outLine', '')
    channel = '1' if '_inLine' in recording else '2'
    rec_chan=f'{rec}_{channel}'

    signal, sample_rate = librosa.load(AUDIO_FILENAME, sr=None)    
    preds, idx_to_label, decoded_prediction, decoded_index, hypothesis_text = get_prediction(asr_model, AUDIO_FILENAME)
    starts=np.hstack([decoded_index*.01, [signal.shape[0]/16000]])
    start_end=np.vstack([starts[0:-1], starts[1:]]).T
    tokens=idx_to_label[decoded_prediction]
    n = len(tokens)
    final=[]
    i = 0
    while i < n:
        text1 = tokens[i]
        start1, end1 = start_end[i]
        if i < n-1:
            j=i+1
            while j < n:
                start2, end2 = start_end[j]
                text2 = tokens[j]
                if text2[0:2]=='##':
                    text1 = f'{text1}{text2[2:]}'
                    end1 = end2
                    j=j+1
                else:
                    break
            i = j
        else:
            i=i+1
        final.append([rec, channel, rec_chan, start1, end1, text1])

    stm_columns = ['recording', 'channel', 'rec_chan', 'start', 'end', 'text']
    df=pd.DataFrame(final, columns=stm_columns)
    stm_fn = f'{stm_dir}/{recording}.stm'
    df.to_csv(stm_fn, index=False, sep='\t', header=False)
    print('saved', stm_fn)
    hyp =' '.join(df['text'].values).replace('(<hes>)','')

    stms_fn=f'stms/farsi/{phase}/{recording}.stm'
    print("reading", stms_fn)
    stm=pd.read_csv(stms_fn, delimiter='\t', header=None, names=stm_columns).dropna()
    stm.columns=stm_columns
    gold=' '.join(stm['text'].values).replace('(<hes>)','')

    wer = word_error_rate(hypotheses=[hypothesis_text], references=[gold])
    print(f"WER {round(wer*100,2)}%: {rec_chan}")
    
    cmd = f"OpenASR_generate_ctm_file.py -f {stm_fn} -o {shipping_dir}"
    print(cmd)
    os.system(cmd)

if __name__=="__main__":
    import sys, tarfile
    from glob import glob
    
    stage, samplerate, challenge, language, phase, model  = sys.argv[1:]

    mfn='../experiments/farsi/2021-09-04_010/farsi-EncDecCTCModelBPE-spe-bpe-1024-lesson_10276.nemo'
    asr_model = nemo_asr.models.EncDecCTCModelBPE.restore_from(mfn)
    asr_model = asr_model.to('cuda')

    samplerate = int(samplerate)
    wave_dir=f'{stage}/{challenge}_{language}/{phase}/wav_nrm'
    wave_files = glob(f"{wave_dir}/*.wav")

    study=f'{language}/{phase}_nrm/{model}'
    stm_dir=f'stm/{study}'
    os.makedirs(stm_dir, exist_ok=True)

    shipping_dir=f'ship/{study}'
    os.system(f'mkdir -p {shipping_dir}')

    for AUDIO_FILENAME in wave_files:
        asr_with_timecode(asr_model, AUDIO_FILENAME, stm_dir, shipping_dir, phase)
        print()
        
    os.chdir(shipping_dir)
    tar_fn=f'../../../catskills_{challenge}_{language}_{phase}_{model}_whole_nrm.tgz'
    with tarfile.open(tar_fn, "w:gz") as tar: 
        for fn in glob('*.ctm'): 
            tar.add(fn)
    os.chdir('../../../..')
    print('saved', tar_fn)
    
