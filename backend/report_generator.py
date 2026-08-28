"""
ZENTRIX AI Audio Intelligence - Evaluation Report Generator
Produces exportable PDF (Print-ready HTML/PDF styling), JSON, and CSV reports
for SIH Round 2 technical evaluation and engineering benchmarking.
"""

import json
import csv
import io
from datetime import datetime, timezone


def generate_json_report(eval_data: dict, model_info: dict) -> str:
    """Generates structured JSON evaluation report."""
    report = {
        "title": "ZENTRIX Speech Enhancement Evaluation Report",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system": {
            "name": "ZENTRIX Defence Noise Suppression & Speech Enhancement",
            "version": "3.0.0-PRO",
            "platform": "SIH Round 2 Defence Intelligence System"
        },
        "model": model_info,
        "evaluation_metrics": eval_data
    }
    return json.dumps(report, indent=2)


def generate_csv_report(eval_data: dict, model_info: dict) -> str:
    """Generates tabular CSV comparison report."""
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["ZENTRIX AI NOISE SUPPRESSION EVALUATION REPORT"])
    writer.writerow(["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow(["Model Name", model_info.get("model_name", "ZENTRIX Temporal Denoiser V3")])
    writer.writerow(["Architecture", model_info.get("architecture", "Temporal Spectral Estimator")])
    writer.writerow([])

    writer.writerow(["METRIC CATEGORY", "METRIC NAME", "INPUT (NOISY)", "OUTPUT (ENHANCED)", "IMPROVEMENT / DELTA"])

    # SNR
    snr = eval_data.get("snr", {})
    snr_type = "(Estimated)" if snr.get("is_estimated") else "(Objective Ground-Truth)"
    writer.writerow(["Signal-to-Noise Ratio", f"SNR (dB) {snr_type}", snr.get("input_snr"), snr.get("output_snr"), f"+{snr.get('improvement_db', 0)} dB"])

    # STOI
    stoi = eval_data.get("stoi", {})
    writer.writerow(["Speech Intelligibility", "STOI (0-1)", stoi.get("input_stoi", "N/A"), stoi.get("output_stoi", "N/A"), f"+{stoi.get('improvement', 'N/A')}"])

    # PESQ
    pesq = eval_data.get("pesq", {})
    writer.writerow(["Perceptual Quality", "PESQ (ITU-T P.862)", pesq.get("input_pesq", "N/A"), pesq.get("output_pesq", "N/A"), f"+{pesq.get('improvement', 'N/A')}"])

    # Telemetry
    telem = eval_data.get("acoustic_telemetry", {})
    writer.writerow(["Acoustic Telemetry", "RMS Energy", telem.get("input_rms"), telem.get("output_rms"), f"{telem.get('output_rms', 0) - telem.get('input_rms', 0):+.5f}"])
    writer.writerow(["Acoustic Telemetry", "Peak Amplitude", telem.get("input_peak"), telem.get("output_peak"), "—"])
    writer.writerow(["Acoustic Telemetry", "Dynamic Range (dB)", telem.get("input_dynamic_range_db"), telem.get("output_dynamic_range_db"), f"{telem.get('output_dynamic_range_db', 0) - telem.get('input_dynamic_range_db', 0):+.2f} dB"])
    writer.writerow(["Acoustic Telemetry", "Spectral Centroid (Hz)", telem.get("input_spectral_centroid_hz"), telem.get("output_spectral_centroid_hz"), "—"])

    # Performance
    perf = eval_data.get("enhancement_performance", {})
    writer.writerow(["Enhancement Performance", "Noise Reduction Ratio", "0%", f"{perf.get('noise_reduction_percentage', 0)}%", f"+{perf.get('noise_reduction_percentage', 0)}%"])
    writer.writerow(["Enhancement Performance", "Speech Preservation Ratio", "100%", f"{perf.get('speech_preservation_percentage', 0)}%", "—"])
    writer.writerow(["Enhancement Performance", "Overall Engineering Score", "—", f"{perf.get('overall_engineering_score', 0)} / 100", "—"])

    # Efficiency
    writer.writerow([])
    writer.writerow(["SYSTEM EFFICIENCY", "VALUE"])
    writer.writerow(["Inference / Processing Latency", f"{eval_data.get('processing_time_ms', 0)} ms"])
    writer.writerow(["Real-Time Factor (RTF)", eval_data.get("realtime_factor", 0)])
    writer.writerow(["Real-Time Capable", "YES (RTF < 1.0)" if eval_data.get("realtime_capable") else "NO"])
    writer.writerow(["Hardware Device", model_info.get("device", "CPU")])

    return output.getvalue()


def generate_html_report(eval_data: dict, model_info: dict) -> str:
    """
    Generates a print-ready standalone HTML report with PDF formatting
    (can be opened and printed/saved as PDF in any browser).
    """
    snr = eval_data.get("snr", {})
    stoi = eval_data.get("stoi", {})
    pesq = eval_data.get("pesq", {})
    telem = eval_data.get("acoustic_telemetry", {})
    perf = eval_data.get("enhancement_performance", {})
    noise = eval_data.get("noise_intelligence", {})

    now_str = datetime.now().strftime("%B %d, %Y - %H:%M:%S")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>ZENTRIX Technical Evaluation Report</title>
    <style>
        @page {{ size: A4; margin: 15mm; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: #ffffff;
            color: #1a202c;
            line-height: 1.5;
            margin: 0;
            padding: 20px;
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid #0f172a;
            padding-bottom: 15px;
            margin-bottom: 20px;
        }}
        .title {{
            font-size: 24px;
            font-weight: 800;
            color: #0f172a;
            letter-spacing: -0.5px;
        }}
        .subtitle {{
            font-size: 13px;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 10px;
            background: #0284c7;
            color: white;
            border-radius: 4px;
            font-size: 11px;
            font-weight: bold;
            letter-spacing: 0.5px;
        }}
        .score-card {{
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 20px;
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            text-align: center;
        }}
        .metric-box {{
            padding: 10px;
            background: white;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
        }}
        .metric-label {{
            font-size: 11px;
            font-weight: bold;
            color: #64748b;
            text-transform: uppercase;
        }}
        .metric-value {{
            font-size: 20px;
            font-weight: 800;
            color: #0f172a;
            margin-top: 4px;
        }}
        .metric-delta {{
            font-size: 12px;
            font-weight: 700;
            color: #16a34a;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 25px;
            font-size: 13px;
        }}
        th, td {{
            padding: 10px 12px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }}
        th {{
            background: #f1f5f9;
            color: #334155;
            font-weight: 700;
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
        }}
        tr:hover {{ background: #f8fafc; }}
        .section-title {{
            font-size: 15px;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 10px;
            border-left: 4px solid #0284c7;
            padding-left: 8px;
        }}
        .footer {{
            margin-top: 30px;
            border-top: 1px solid #e2e8f0;
            padding-top: 12px;
            font-size: 11px;
            color: #94a3b8;
            display: flex;
            justify-content: space-between;
        }}
        @media print {{
            body {{ padding: 0; }}
            .no-print {{ display: none; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <div>
            <div class="title">ZENTRIX</div>
            <div class="subtitle">AI Defence Noise Suppression & Speech Enhancement</div>
        </div>
        <div style="text-align: right;">
            <span class="badge">SIH ROUND 2 AUDIT</span>
            <div style="font-size: 11px; color: #64748b; margin-top: 5px;">{now_str}</div>
        </div>
    </div>

    <div class="score-card">
        <div class="metric-box">
            <div class="metric-label">SNR Improvement</div>
            <div class="metric-value">+{snr.get('improvement_db', 0)} dB</div>
            <div class="metric-delta">↑ Noise Suppressed</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Speech Intelligibility</div>
            <div class="metric-value">{stoi.get('output_stoi') if stoi.get('output_stoi') is not None else 'N/A'}</div>
            <div class="metric-delta">{stoi.get('output_interpretation', 'STOI Ground-Truth')}</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Processing Latency</div>
            <div class="metric-value">{eval_data.get('processing_time_ms', 0)} ms</div>
            <div class="metric-delta">RTF: {eval_data.get('realtime_factor', 0)} ({'Real-Time' if eval_data.get('realtime_capable') else 'Offline'})</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Engineering Score</div>
            <div class="metric-value">{perf.get('overall_engineering_score', 0)} / 100</div>
            <div class="metric-delta">Composite Index</div>
        </div>
    </div>

    <div class="section-title">Objective Speech Quality & Telemetry Comparison</div>
    <table>
        <thead>
            <tr>
                <th>Evaluation Metric</th>
                <th>Noisy Input</th>
                <th>ZENTRIX Enhanced</th>
                <th>Delta / Improvement</th>
                <th>Status / Evaluation Method</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Signal-to-Noise Ratio (SNR)</strong></td>
                <td>{snr.get('input_snr', 0)} dB</td>
                <td><strong>{snr.get('output_snr', 0)} dB</strong></td>
                <td style="color: #16a34a; font-weight: bold;">+{snr.get('improvement_db', 0)} dB</td>
                <td><small>{snr.get('evaluation_method')}</small></td>
            </tr>
            <tr>
                <td><strong>STOI Intelligibility (0 - 1.0)</strong></td>
                <td>{stoi.get('input_stoi', 'N/A')}</td>
                <td><strong>{stoi.get('output_stoi', 'N/A')}</strong></td>
                <td style="color: #16a34a; font-weight: bold;">{f"+{stoi.get('improvement')}" if stoi.get('improvement') is not None else '—'}</td>
                <td><small>{stoi.get('output_interpretation')}</small></td>
            </tr>
            <tr>
                <td><strong>PESQ Perceptual Quality</strong></td>
                <td>{pesq.get('input_pesq', 'N/A')}</td>
                <td><strong>{pesq.get('output_pesq', 'N/A')}</strong></td>
                <td>{f"+{pesq.get('improvement')}" if pesq.get('improvement') is not None else '—'}</td>
                <td><small>{pesq.get('output_interpretation')}</small></td>
            </tr>
            <tr>
                <td><strong>RMS Energy Level</strong></td>
                <td>{telem.get('input_rms', 0)} ({telem.get('input_dbfs', 0)} dBFS)</td>
                <td>{telem.get('output_rms', 0)} ({telem.get('output_dbfs', 0)} dBFS)</td>
                <td>{telem.get('output_dbfs', 0) - telem.get('input_dbfs', 0):+.1f} dBFS</td>
                <td><small>Noise attenuation dynamic</small></td>
            </tr>
            <tr>
                <td><strong>Dynamic Range</strong></td>
                <td>{telem.get('input_dynamic_range_db', 0)} dB</td>
                <td><strong>{telem.get('output_dynamic_range_db', 0)} dB</strong></td>
                <td>{telem.get('output_dynamic_range_db', 0) - telem.get('input_dynamic_range_db', 0):+.1f} dB</td>
                <td><small>Speech clarity expansion</small></td>
            </tr>
            <tr>
                <td><strong>Spectral Flatness</strong></td>
                <td>{telem.get('input_spectral_flatness', 0)}</td>
                <td>{telem.get('output_spectral_flatness', 0)}</td>
                <td>—</td>
                <td><small>Tonal harmonicity recovery</small></td>
            </tr>
            <tr>
                <td><strong>Noise Reduction Ratio</strong></td>
                <td>0.0%</td>
                <td><strong>{perf.get('noise_reduction_percentage', 0)}%</strong></td>
                <td style="color: #16a34a; font-weight: bold;">+{perf.get('noise_reduction_percentage', 0)}%</td>
                <td><small>Noise Floor Power Suppression</small></td>
            </tr>
            <tr>
                <td><strong>Speech Preservation Ratio</strong></td>
                <td>100.0%</td>
                <td><strong>{perf.get('speech_preservation_percentage', 0)}%</strong></td>
                <td>—</td>
                <td><small>Speech spectral retention</small></td>
            </tr>
        </tbody>
    </table>

    <div class="section-title">AI Model & Deployment Specifications</div>
    <table>
        <tbody>
            <tr>
                <td width="30%"><strong>Model Architecture</strong></td>
                <td>{model_info.get('model_name', 'ZENTRIX Temporal CRN V3')} ({model_info.get('architecture', 'Temporal Estimator')})</td>
                <td width="25%"><strong>Total Parameters</strong></td>
                <td>{model_info.get('parameter_count', '592,641'):,}</td>
            </tr>
            <tr>
                <td><strong>Acoustic Transform</strong></td>
                <td>STFT ({model_info.get('n_fft', 512)} FFT, {model_info.get('hop_length', 256)} Hop, 16 kHz Sample Rate)</td>
                <td><strong>Model File Size</strong></td>
                <td>{model_info.get('file_size_mb', '2.37')} MB</td>
            </tr>
            <tr>
                <td><strong>Acoustic Context Window</strong></td>
                <td>3 Frames ({model_info.get('receptive_field_ms', 48)} ms Receptive Field)</td>
                <td><strong>Inference Hardware</strong></td>
                <td>{model_info.get('device', 'CPU')}</td>
            </tr>
            <tr>
                <td><strong>Detected Acoustic Signature</strong></td>
                <td><strong>{noise.get('category', 'Tactical Defence Noise')}</strong> ({noise.get('type', 'Non-Stationary')})</td>
                <td><strong>Classification Confidence</strong></td>
                <td>{noise.get('confidence', 90.0)}%</td>
            </tr>
        </tbody>
    </table>

    <div class="footer">
        <div>ZENTRIX Speech Enhancement Platform • SIH Round 2 Defence Intelligence</div>
        <div>Page 1 of 1 • Official Evaluation Telemetry</div>
    </div>
</body>
</html>"""
    return html
