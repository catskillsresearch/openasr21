import librosa
import numpy as np
from perform_cut import perform_cut
from longest_region import longest_region
from voice_activity_detect import voice_activity_detect

def segment_audio_on_silence_midpoints(vad_model, wave_file, samplerate, maxduration):
    audio, sample_rate = librosa.load(wave_file, sr=samplerate)
    duration=audio.shape[0]/sample_rate
    time_grid,vad_pred=voice_activity_detect(vad_model, wave_file, 0.4, 0.01, 0.05)
    audio_time_grid=np.arange(audio.shape[0])/sample_rate
    speech=np.array([(x,0) for x,y in zip(time_grid, vad_pred) if y>0])
    silent=np.array([(x,0) for x,y in zip(time_grid, vad_pred) if y==0])
    ladder=np.cumsum(vad_pred)
    silences=[]
    for rung in np.unique(ladder):
        X,=np.where(ladder==rung)
        silences.append((X[0],X[-1],X.shape[0]))
    silence_lengths={x:0 for x in set([z for x,y,z in silences])}
    for x,y,z in silences:
        silence_lengths[z] += 1
    desired_segments = int((vad_pred.shape[0]/100)/maxduration)
    desired_segments
    cuts=[y for x,y in list(reversed(sorted([(z, (x+y)/200) for x,y,z in silences])))]
    regions=[(0,duration)]
    for cut in cuts:
        if longest_region(regions) <= maxduration:
            break
        regions = perform_cut(regions, cut)   
    return regions
