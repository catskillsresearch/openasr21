#!/home/catskills/anaconda3/envs/nemo/bin/python
# coding: utf-8

from get_model import get_model
from split_artifact import split_artifact
from save_splits import save_splits
from tqdm.auto import tqdm

def platinum_splitter():
    asr_model, corpus = get_model()
    n = 0
    problems = []
    for id, artifact in enumerate(corpus):
        try:
            split, merge_text, signal, sample_rate = split_artifact(asr_model, artifact)
        except:
            print(f"[{id}] ERROR in split_artifact")
            problems.append(id)
            continue
        if artifact['text']==merge_text:
            try:
                m = save_splits(signal, sample_rate, artifact, split)
                if m:
                    print(f"[{id}] {m} splits out of {len(merge_text.split(' '))} words")
            except:
                print(f"[{id}] ERROR in save_splits")
                continue
            n += m
    print(f"{n} splits added to training corpus")

if __name__=="__main__":
    platinum_splitter()
