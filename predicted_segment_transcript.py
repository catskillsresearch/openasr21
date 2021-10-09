from IPython.display import Audio 
from IPython.core.display import display
import matplotlib.pylab as plt
import numpy as np
from transcribe import transcribe
from normalize import normalize
from smooth import smooth
from extremize import extremize
from mask_boundaries import mask_boundaries
from allocate_pred_to_speech_segments import allocate_pred_to_speech_segments

def predicted_segment_transcript(sample_rate, model, audio, start, end, s_dB_mean, samples_per_spect, dt_S, debug=False):
    clip_audio=audio[start:end]
    prediction=transcribe(sample_rate, model, clip_audio)
    if debug:
        print(f"PRED {start/sample_rate:2f} {prediction}")
        display(Audio(clip_audio,rate=sample_rate))
        plt.plot(clip_audio)
    spec_start=int(start/samples_per_spect)
    spec_end=int(end/samples_per_spect)
    clip_power=s_dB_mean[spec_start:spec_end]
    normalized_power=normalize(np.copy(clip_power))
    timeline=np.arange(spec_start,spec_end)*dt_S
    w=min(30, normalized_power.shape[0])
    smoothed_normalized_power=normalize(smooth(normalized_power,w))
    speech_mask=extremize(smoothed_normalized_power, 0.2)
    speech_segments=mask_boundaries(speech_mask)+spec_start
    spec_to_words=allocate_pred_to_speech_segments(prediction, speech_segments)
    if len(spec_to_words)==0:
        return None
    segment_transcript = [(spec1*dt_S, (spec2-spec1)*dt_S, word) for spec1, spec2, word in spec_to_words]
    return segment_transcript, timeline, normalized_power, speech_mask, clip_audio
