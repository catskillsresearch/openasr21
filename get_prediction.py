import numpy as np
from softmax import softmax
from clr import clr

def get_prediction(asr_model, AUDIO_FILENAME):
    idx_to_label=np.array(list(asr_model.decoder.vocabulary) + [' '])
    files = [AUDIO_FILENAME]
    logits = asr_model.transcribe(files, logprobs=True)[0]
    clr()
    probs=softmax(logits)
    preds = np.argmax(probs, axis=1)
    decoded_prediction = []
    decoded_index = []
    blank_id=1024
    previous = blank_id
    for i, p in enumerate(preds):
        if (p != previous or previous == blank_id) and p != blank_id:
            decoded_prediction.append(p)
            decoded_index.append(i)
        previous = p
    decoded_prediction=np.array(decoded_prediction)
    decoded_index=np.array(decoded_index)
    hypothesis_text='&'.join(idx_to_label[decoded_prediction]).replace('&##','').replace('&',' ')
    return preds, idx_to_label, decoded_prediction, decoded_index, hypothesis_text
