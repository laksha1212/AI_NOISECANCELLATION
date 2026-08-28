import sounddevice as sd
import soundfile as sf

duration = 10
sample_rate = 16000

print("🎤 Recording started...")
print("Speak normally for 10 seconds.")

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="float32"
)

sd.wait()

sf.write("output/mic_test.wav", audio, sample_rate)

print("✅ Recording finished!")
print("Saved as: output/mic_test.wav")