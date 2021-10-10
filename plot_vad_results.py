import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import librosa

def plot_vad_results(results, audio, sample_rate, threshold=0.4, figsize=[30,10], xlim = None):
    plt.figure(figsize=figsize)
    dur = audio.shape[0]/sample_rate
    num = len(results)
    for i in range(num):
        len_pred = len(results[i][2]) 
        FRAME_LEN = results[i][0]
        ax1 = plt.subplot(num+1,1,i+1)

        ax1.plot(np.arange(audio.size) / sample_rate, audio, 'b')
        ax1.set_xlim([-0.01, int(dur)+1]) 
        ax1.tick_params(axis='y', labelcolor= 'b')
        ax1.set_ylabel('Signal')
        ax1.set_ylim([-1,  1])
        if xlim:
            ax1.set_xlim(*xlim)

        proba_s = results[i][4]
        pred = [1 if p > threshold else 0 for p in proba_s]
        ax2 = ax1.twinx()
        ax2.plot(np.arange(len_pred)/(1/results[i][0]), np.array(pred)  , 'r', label='pred')
        ax2.plot(np.arange(len_pred)/(1/results[i][0]), np.array(proba_s) ,  'g--', label='speech prob')
        ax2.tick_params(axis='y', labelcolor='r')
        legend = ax2.legend(loc='lower right', shadow=True)
        ax1.set_ylabel('prediction')
        if xlim:
            ax2.set_xlim(*xlim)
        ax2.set_title(f'step {results[i][0]}s, buffer size {results[i][1]}s')
        ax2.set_ylabel('Preds and Probas')

    ax = plt.subplot(num+1,1,i+2)
    S = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=64, fmax=8000)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sample_rate, fmax=8000)
    ax.set_title('Mel-frequency spectrogram')
    ax.grid()
