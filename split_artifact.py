#!/home/catskills/anaconda3/envs/nemo/bin/python
# coding: utf-8

import numpy as np
from get_signal import get_signal
from get_prediction import get_prediction
from centiseconds_to_samples import centiseconds_to_samples

def split_artifact(asr_model, artifact):
    signal, sample_rate, AUDIO_FILENAME = get_signal(artifact)
    preds, idx_to_label, decoded_prediction, decoded_index, hypothesis_text = get_prediction(asr_model, AUDIO_FILENAME)
    X=decoded_index
    Y=decoded_prediction
    merged = True
    L1 = [(x,[y],idx_to_label[y]) for x,y in zip(X,Y)]
    while merged:
        merged = False
        L2 = []
        n = len(L1)
        i = 0
        while i < n:
            if i == 0:
                L2.append(L1[i])
                i=i+1
                continue
            if i == n-1:
                L2.append(L1[i])
                i=i+1
                continue
            time1, tokens1, text1 = L1[i]
            time2, tokens2, text2 = L1[i+1]
            if text2[0] == '#':
                L2.append((time1, tokens1 + tokens2, text1 + text2[2:]))
                i=i+2
                merged = True
                continue
            else:
                L2.append(L1[i])
                i=i+1
                continue
        L1 = L2
    merge_text=' '.join([z for x,y,z in L1])
    max_offset = preds.shape[0]
    starts = np.array([x for x,y,z in L1]+[max_offset])
    start_end=[(centiseconds_to_samples(sample_rate, starts[i]), centiseconds_to_samples(sample_rate, starts[i+1]))
               for i in range(len(starts)-1)]
    words = [z for x,y,z in L1]
    split = list(zip(words, start_end))
    return split, merge_text, signal, sample_rate