"""
ZENTRIX AI Audio Intelligence - Automated Verification Test Suite
Verifies audio pipelines, STFT/ISTFT, neural inference, SNR, STOI, PESQ,
real-time streaming, and FastAPI API contracts.
"""

import os
import sys
import unittest
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

# Ensure noise_cancellation directory is in python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.main import app
from backend.inference import (
    load_model,
    enhance_audio,
    get_model_info,
    get_stream_denoiser,
    SAMPLE_RATE,
    DEFAULT_N_FFT,
    DEFAULT_HOP_LENGTH
)
from backend.evaluation import (
    calculate_objective_snr,
    estimate_reference_free_snr,
    calculate_stoi,
    calculate_rms,
    calculate_peak,
    calculate_dynamic_range,
    calculate_spectral_features,
    classify_noise_signature,
    calculate_enhancement_score,
    evaluate_audio_enhancement,
    generate_waveform_points,
    generate_spectrogram_matrix
)
from backend.report_generator import (
    generate_json_report,
    generate_csv_report,
    generate_html_report
)


class TestZentrixPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.test_dir = os.path.join(BASE_DIR, "output", "automated_tests")
        os.makedirs(cls.test_dir, exist_ok=True)

        # Generate synthetic test clean and noisy audio files (16 kHz, 2 seconds)
        t = np.linspace(0, 2.0, 32000, endpoint=False)
        # Synthetic speech harmonic signal (fundamental 180Hz + harmonics)
        cls.clean_signal = (
            0.4 * np.sin(2 * np.pi * 180 * t) +
            0.25 * np.sin(2 * np.pi * 360 * t) +
            0.15 * np.sin(2 * np.pi * 540 * t)
        ).astype(np.float32)

        # Add broadband gaussian noise
        noise = (0.2 * np.random.randn(len(t))).astype(np.float32)
        cls.noisy_signal = (cls.clean_signal + noise).astype(np.float32)

        cls.clean_wav = os.path.join(cls.test_dir, "test_clean.wav")
        cls.noisy_wav = os.path.join(cls.test_dir, "test_noisy.wav")
        cls.enhanced_wav = os.path.join(cls.test_dir, "test_enhanced.wav")

        sf.write(cls.clean_wav, cls.clean_signal, SAMPLE_RATE)
        sf.write(cls.noisy_wav, cls.noisy_signal, SAMPLE_RATE)

    def test_01_model_loading_and_introspection(self):
        """Test ZENTRIX neural network checkpoint loading and parameter metadata."""
        model = load_model()
        self.assertIsNotNone(model, "Model should load successfully")
        
        info = get_model_info()
        self.assertEqual(info["sample_rate"], 16000)
        self.assertEqual(info["n_fft"], 512)
        self.assertEqual(info["hop_length"], 256)
        self.assertEqual(info["features"], 257)
        self.assertGreater(info["parameter_count"], 500000, "Parameter count should be ~592K")

    def test_02_snr_calculations(self):
        """Test objective mathematical SNR and reference-free estimated SNR."""
        obj_snr_noisy = calculate_objective_snr(self.clean_signal, self.noisy_signal)
        self.assertGreater(obj_snr_noisy, 0.0, "Objective SNR of noisy signal should be positive")
        self.assertLess(obj_snr_noisy, 20.0, "Objective SNR of noisy signal should be moderate")

        # Perfect match test
        perfect_snr = calculate_objective_snr(self.clean_signal, self.clean_signal)
        self.assertEqual(perfect_snr, 60.0, "Identical clean audio should cap at 60 dB SNR")

        # Reference-free estimation test
        est_snr = estimate_reference_free_snr(self.noisy_signal)
        self.assertIsInstance(est_snr, float)

    def test_03_stoi_calculation(self):
        """Test Short-Time Objective Intelligibility calculation."""
        stoi_res = calculate_stoi(self.clean_signal, self.noisy_signal, SAMPLE_RATE)
        if stoi_res["available"]:
            self.assertGreaterEqual(stoi_res["score"], 0.0)
            self.assertLessEqual(stoi_res["score"], 1.0)
            self.assertIn(stoi_res["rating"], ["Poor", "Fair", "Good", "Excellent"])

    def test_04_acoustic_telemetry(self):
        """Test RMS, Peak, Dynamic Range, and Spectral Features."""
        rms = calculate_rms(self.noisy_signal)
        peak = calculate_peak(self.noisy_signal)
        dr = calculate_dynamic_range(self.noisy_signal)
        spec = calculate_spectral_features(self.noisy_signal, SAMPLE_RATE)

        self.assertGreater(rms, 0.0)
        self.assertGreater(peak, 0.0)
        self.assertGreater(dr, 0.0)
        self.assertIn("spectral_centroid_hz", spec)
        self.assertIn("spectral_flatness", spec)

    def test_05_audio_enhancement_pipeline(self):
        """Test full file-based neural enhancement pipeline."""
        eval_res = enhance_audio(self.noisy_wav, self.enhanced_wav, clean_path=self.clean_wav)
        
        self.assertTrue(os.path.exists(self.enhanced_wav), "Enhanced WAV file must be saved")
        self.assertTrue(eval_res["has_reference_clean"])
        self.assertGreater(eval_res["duration_sec"], 1.8)
        self.assertLess(eval_res["realtime_factor"], 1.0, "Processing should be real-time capable (RTF < 1.0)")
        self.assertTrue(eval_res["realtime_capable"])

        # Check visualizers
        vis = eval_res["visualizations"]
        self.assertIn("noisy_waveform", vis)
        self.assertIn("enhanced_waveform", vis)
        self.assertIn("noisy_spectrogram", vis)
        self.assertIn("enhanced_spectrogram", vis)
        self.assertEqual(len(vis["noisy_waveform"]), 600)

    def test_06_realtime_stream_denoiser(self):
        """Test real-time PCM16 streaming chunk processor."""
        streamer = get_stream_denoiser()
        
        # 1024-sample PCM16 chunk (~64ms)
        pcm_chunk = (self.noisy_signal[:1024] * 32767.0).astype(np.int16).tobytes()
        out_bytes, telemetry = streamer.process_chunk(pcm_chunk)

        self.assertEqual(len(out_bytes), len(pcm_chunk), "Output PCM byte count must equal input")
        self.assertIn("latency_ms", telemetry)
        self.assertIn("rtf", telemetry)
        self.assertLess(telemetry["latency_ms"], 30.0, "Single chunk latency should be under 30ms")

    def test_07_noise_classifier(self):
        """Test acoustic feature noise classification."""
        noise_info = classify_noise_signature(self.noisy_signal, SAMPLE_RATE, filename="artillery_gun_test.wav")
        self.assertIn("category", noise_info)
        self.assertIn("type", noise_info)
        self.assertGreaterEqual(noise_info["confidence"], 50.0)

    def test_08_report_generation(self):
        """Test PDF, JSON, and CSV report generators."""
        dummy_eval = {
            "snr": {"input_snr": 5.2, "output_snr": 16.8, "improvement_db": 11.6, "is_estimated": False},
            "stoi": {"input_stoi": 0.62, "output_stoi": 0.91, "improvement": 0.29},
            "pesq": {"input_pesq": 1.72, "output_pesq": 2.87, "improvement": 1.15},
            "acoustic_telemetry": {"input_rms": 0.08, "output_rms": 0.05, "input_dynamic_range_db": 38.0, "output_dynamic_range_db": 48.0},
            "enhancement_performance": {"noise_reduction_percentage": 78.4, "speech_preservation_percentage": 94.2, "overall_engineering_score": 88.0},
            "noise_intelligence": {"category": "MILITARY ENGINE", "type": "Stationary", "confidence": 94.0}
        }
        model_info = get_model_info()

        json_rep = generate_json_report(dummy_eval, model_info)
        self.assertIn("ZENTRIX", json_rep)

        csv_rep = generate_csv_report(dummy_eval, model_info)
        self.assertIn("SNR (dB)", csv_rep)

        html_rep = generate_html_report(dummy_eval, model_info)
        self.assertIn("<!DOCTYPE html>", html_rep)
        self.assertIn("ZENTRIX", html_rep)

    def test_09_fastapi_rest_endpoints(self):
        """Test REST API endpoint contracts."""
        # /health
        res_health = self.client.get("/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.json()["status"], "online")

        # /api/status
        res_status = self.client.get("/api/status")
        self.assertEqual(res_status.status_code, 200)
        self.assertEqual(res_status.json()["backend"], "online")

        # /api/model/info
        res_model = self.client.get("/api/model/info")
        self.assertEqual(res_model.status_code, 200)
        self.assertTrue(res_model.json()["success"])

        # /api/system/status
        res_sys = self.client.get("/api/system/status")
        self.assertEqual(res_sys.status_code, 200)
        self.assertIn("cpu_usage_percent", res_sys.json())

        # /api/samples
        res_samples = self.client.get("/api/samples")
        self.assertEqual(res_samples.status_code, 200)
        self.assertTrue(res_samples.json()["success"])

        # /api/report/generate (JSON format)
        res_rep = self.client.post("/api/report/generate", json={"format": "json", "metrics": {}})
        self.assertEqual(res_rep.status_code, 200)

        # /api/report/generate (CSV format)
        res_rep_csv = self.client.post("/api/report/generate", json={"format": "csv", "metrics": {}})
        self.assertEqual(res_rep_csv.status_code, 200)

        # /api/report/generate (PDF/HTML format)
        res_rep_html = self.client.post("/api/report/generate", json={"format": "pdf", "metrics": {}})
        self.assertEqual(res_rep_html.status_code, 200)


if __name__ == "__main__":
    unittest.main()
