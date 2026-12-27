# Shim minimo: so load/save/resample (unico uso do MOSS), via soundfile.
import soundfile as _sf
import torch as _torch
import torch.nn.functional as _F

class _Functional:
    @staticmethod
    def resample(waveform, orig_freq, new_freq):
        if orig_freq == new_freq:
            return waveform
        n = int(round(waveform.shape[-1] * new_freq / orig_freq))
        return _F.interpolate(waveform.unsqueeze(0).float(), size=n, mode="linear", align_corners=False).squeeze(0)

functional = _Functional()

def load(path):
    data, sr = _sf.read(str(path), always_2d=True, dtype="float32")
    return _torch.from_numpy(data.T.copy()), sr

def save(path, waveform, sample_rate):
    _sf.write(str(path), waveform.detach().cpu().numpy().T, sample_rate)
