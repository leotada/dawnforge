/// Single-stream SDL3 playback engine (legacy simple API).
/// For polyphonic mixing, buses, DSP, and streaming, use `AudioMixer`.
module engine.audio.simple;

import std.string : fromStringz;

import bindings.sdl3;
import engine.audio.clip : AudioClip;
import engine.audio.recovery : openDefaultAudioStream;
import engine.core.log;

@safe:

/// Single-stream audio engine. One shared playback stream; `play()` queues
/// PCM samples for immediate playback.
struct AudioEngine {
    private SDL_AudioStream* stream;
    private SDL_AudioSpec    openSpec;
    private bool _ready;

    @disable this(this);

    /// Open the default playback device with a sensible default format.
    /// Returns a zero-initialized engine (`isReady == false`) on failure.
    static AudioEngine create(int sampleRate = 48000, int channels = 2) @trusted {
        AudioEngine a;
        a.openSpec.format   = SDL_AudioFormat.SDL_AUDIO_F32LE;
        a.openSpec.channels = channels;
        a.openSpec.freq     = sampleRate;
        a.stream = SDL_OpenAudioDeviceStream(
            SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &a.openSpec, null, null);
        if (a.stream is null) {
            err("SDL_OpenAudioDeviceStream failed: ", fromStringz(SDL_GetError()));
            return a;
        }
        SDL_ResumeAudioStreamDevice(a.stream);
        a._ready = true;
        info("Audio engine online: ", sampleRate, "Hz, ", channels, " ch, F32LE");
        return a;
    }

    bool isReady() const nothrow @nogc { return _ready; }

    /// Queue an entire clip into the playback stream.
    bool play(ref const AudioClip clip) @trusted nothrow @nogc {
        if (!_ready || !clip.isValid) return false;
        return SDL_PutAudioStreamData(stream, clip.data, cast(int) clip.length);
    }

    /// Stop all audio immediately and clear the playback queue.
    void stop() @trusted nothrow @nogc {
        if (_ready) SDL_ClearAudioStream(stream);
    }

    /// Reopen the default playback device stream using the configured format.
    bool reopenDefault() @trusted nothrow @nogc {
        if (stream !is null) {
            SDL_DestroyAudioStream(stream);
            stream = null;
        }
        _ready = false;
        if (openSpec.channels <= 0 || openSpec.freq <= 0) return false;
        stream = openDefaultAudioStream(openSpec.freq, openSpec.channels, null, null);
        _ready = stream !is null;
        return _ready;
    }

    void destroy() @trusted nothrow @nogc {
        if (stream !is null) {
            SDL_DestroyAudioStream(stream);
            stream = null;
        }
        _ready = false;
    }
}
