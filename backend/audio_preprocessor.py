import numpy as np


class AudioAnalyzer:

    def __init__(self, sample_rate=16000):

        self.sample_rate = sample_rate

    def rms(self, audio):

        if len(audio) == 0:
            return 0.0

        return float(
            np.sqrt(
                np.mean(audio ** 2)
            )
        )

    def peak(self, audio):

        if len(audio) == 0:
            return 0.0

        return float(
            np.max(np.abs(audio))
        )

    def dbfs(self, audio):

        rms = self.rms(audio)

        if rms <= 1e-10:
            return -100.0

        return float(
            20 * np.log10(rms)
        )

    def analyze(self, noisy, enhanced):

        noisy_rms = self.rms(noisy)
        enhanced_rms = self.rms(enhanced)

        noisy_db = self.dbfs(noisy)
        enhanced_db = self.dbfs(enhanced)

        peak = self.peak(enhanced)

        return {

            "input_rms": round(noisy_rms, 6),

            "output_rms": round(
                enhanced_rms,
                6
            ),

            "input_dbfs": round(
                noisy_db,
                2
            ),

            "output_dbfs": round(
                enhanced_db,
                2
            ),

            "peak": round(
                peak,
                4
            )
        }