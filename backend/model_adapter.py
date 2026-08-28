import torch
import numpy as np
import librosa


class DenoiserModel:

    def __init__(self, model_path):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Device:", self.device)
        print("Loading model:", model_path)

        self.model = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )

        self.model.eval()

        self.n_fft = 512
        self.hop_length = 256
        self.sample_rate = 16000

        print("✓ AI model loaded")
        print("N FFT:", self.n_fft)
        print("Hop:", self.hop_length)
        print("Sample rate:", self.sample_rate)

    def enhance(self, audio):

        """
        audio:
            numpy float32 array
            range approximately [-1, 1]

        returns:
            enhanced audio
        """

        audio = np.asarray(audio, dtype=np.float32)

        if len(audio) < self.n_fft:
            return audio

        # STFT
        stft = librosa.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )

        magnitude = np.abs(stft)
        phase = np.angle(stft)

        # 257 frequency bins for N_FFT=512
        features = magnitude.T

        x = torch.tensor(
            features,
            dtype=torch.float32,
            device=self.device
        )

        # Add batch dimension
        x = x.unsqueeze(0)

        with torch.no_grad():

            prediction = self.model(x)

        prediction = prediction.squeeze(0)

        enhanced_mag = prediction.cpu().numpy()

        # Safety
        enhanced_mag = np.maximum(enhanced_mag, 0)

        # Make sure dimensions match
        min_time = min(
            enhanced_mag.shape[0],
            magnitude.shape[1]
        )

        enhanced_mag = enhanced_mag[:min_time]
        phase = phase[:, :min_time]

        # Reconstruct STFT
        enhanced_stft = (
            enhanced_mag.T *
            np.exp(1j * phase)
        )

        enhanced_audio = librosa.istft(
            enhanced_stft,
            hop_length=self.hop_length,
            length=len(audio)
        )

        enhanced_audio = enhanced_audio.astype(np.float32)

        # Prevent clipping
        peak = np.max(np.abs(enhanced_audio))

        if peak > 0.99:
            enhanced_audio = enhanced_audio / peak * 0.99

        return enhanced_audio