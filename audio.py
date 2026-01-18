import numpy as np
import time
import sys

# Set matplotlib backend before importing pyplot (fixes macOS crashes)
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt

# Try to import sounddevice for audio (more stable than simpleaudio on macOS)
try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except (ImportError, OSError) as e:
    print(f"Warning: Audio not available ({e}). Running visual-only mode.")
    AUDIO_AVAILABLE = False

###############################################################################
# Parameters
###############################################################################

SAMPLE_RATE = 44100
MOD_FREQ = 40.0        # gamma frequency
BLOCK_SIZE = 2048
VOLUME = 0.7
LOUDNESS_BOOST = 3.0
FPS_VIS = 30           # reduced for stability

###############################################################################
# Envelope (MIT / PNAS exact)
###############################################################################

def gamma_envelope(t):
    return 0.5 * (1.0 + np.sin(2 * np.pi * MOD_FREQ * t))

###############################################################################
# Visual setup - Dashboard with waveform and flicker
###############################################################################

plt.ion()
fig, (ax_wave, ax_flicker) = plt.subplots(1, 2, figsize=(10, 4))
fig.suptitle("Gamma Stimulation Dashboard (40 Hz)", fontsize=12)

# Waveform panel
ax_wave.set_title("Audio Waveform & Envelope")
ax_wave.set_xlabel("Time (ms)")
ax_wave.set_ylabel("Amplitude")
ax_wave.set_xlim(0, BLOCK_SIZE / SAMPLE_RATE * 1000)
ax_wave.set_ylim(-1.2, 1.2)
time_ms = np.arange(BLOCK_SIZE) / SAMPLE_RATE * 1000
line_signal, = ax_wave.plot(time_ms, np.zeros(BLOCK_SIZE), 'b-', lw=0.5, alpha=0.7, label='Signal')
line_envelope, = ax_wave.plot(time_ms, np.zeros(BLOCK_SIZE), 'r-', lw=2, label='Envelope')
ax_wave.legend(loc='upper right')
ax_wave.grid(True, alpha=0.3)

# Flicker panel
ax_flicker.set_title("40 Hz Flicker")
ax_flicker.set_axis_off()
img = ax_flicker.imshow(np.ones((200, 200)), cmap="gray", vmin=0, vmax=1)

plt.tight_layout()

###############################################################################
# Main loop (with error handling)
###############################################################################

print("Real-time gamma stimulation running (Ctrl+C to stop)")
if not AUDIO_AVAILABLE:
    print("  -> Visual only mode (no audio)")

t0 = time.perf_counter()
phase = 0

try:
    while plt.fignum_exists(fig.number):  # Stop if window is closed
        # Time vector for this block
        t = (np.arange(BLOCK_SIZE) + phase) / SAMPLE_RATE
        phase += BLOCK_SIZE

        envelope = gamma_envelope(t)
        noise = np.random.randn(BLOCK_SIZE)
        noise /= np.max(np.abs(noise)) + 1e-12

        signal = noise * envelope * VOLUME * LOUDNESS_BOOST

        # Normalize signal for display
        signal_normalized = signal / (np.max(np.abs(signal)) + 1e-12)

        # Audio playback with error handling
        if AUDIO_AVAILABLE:
            try:
                # Stereo float32 for sounddevice
                stereo = np.column_stack([signal, signal]).astype(np.float32)
                stereo /= np.max(np.abs(stereo)) + 1e-12

                # Play (blocking=False for non-blocking)
                sd.play(stereo, SAMPLE_RATE)
            except Exception as e:
                print(f"Audio error: {e}")
                AUDIO_AVAILABLE = False

        # Update waveform visualization
        line_signal.set_ydata(signal_normalized)
        line_envelope.set_ydata(envelope)

        # Update flicker visualization
        brightness = gamma_envelope(np.array([time.perf_counter() - t0]))[0]
        img.set_array(np.full((200, 200), brightness))

        # Redraw
        try:
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(1 / FPS_VIS)
        except Exception:
            break  # Window was closed

        # Wait for audio to finish
        if AUDIO_AVAILABLE:
            try:
                sd.wait()
            except Exception:
                pass

except KeyboardInterrupt:
    print("\nStopped by user.")
except Exception as e:
    print(f"\nError: {e}")
finally:
    # Cleanup
    plt.close('all')
    print("Cleanup complete.")
