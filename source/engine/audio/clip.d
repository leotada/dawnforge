/// Raw PCM audio clip loaded from WAV or OGG Vorbis (via `stb_vorbis`).
/// Owns SDL-allocated memory that must be freed via `destroy()`.
module engine.audio.clip;

import std.string : fromStringz;

import bindings.sdl3;
import engine.core.log;

@safe:

/// Raw PCM audio clip loaded from a WAV or OGG file. Owns SDL-allocated memory
/// that must be freed via `destroy()`.
struct AudioClip {
    SDL_AudioSpec spec;
    ubyte* data;
    uint   length;

    @disable this(this);

    static AudioClip loadWav(string path) @trusted {
        import engine.assets.pak : readAssetBytes;
        AudioClip clip;
        ubyte[] bytes;
        if (!readAssetBytes(path, bytes) || bytes.length == 0) {
            err("AudioClip.loadWav failed to read '", path, "'");
            return clip;
        }
        auto io = SDL_IOFromConstMem(bytes.ptr, bytes.length);
        if (io is null || !SDL_LoadWAV_IO(io, true, &clip.spec, &clip.data, &clip.length)) {
            err("SDL_LoadWAV_IO failed for '", path, "': ", fromStringz(SDL_GetError()));
            return clip;
        }
        info("Loaded WAV: ", path, " (", clip.length, " bytes, ", clip.spec.channels, " ch, ", clip.spec.freq, " Hz)");
        return clip;
    }

    /// Decode an OGG Vorbis byte buffer into an F32LE interleaved `AudioClip` using `stb_vorbis`.
    static AudioClip loadOggMemory(scope const(ubyte)[] oggBytes) @trusted {
        import bindings.stb_vorbis : stb_vorbis_close, stb_vorbis_get_info,
            stb_vorbis_get_samples_float_interleaved, stb_vorbis_open_memory,
            stb_vorbis_stream_length_in_samples;

        AudioClip clip;
        if (oggBytes.length == 0 || oggBytes.length > int.max)
            return clip;

        int errCode = 0;
        auto v = stb_vorbis_open_memory(oggBytes.ptr, cast(int) oggBytes.length, &errCode, null);
        if (v is null) {
            err("AudioClip.loadOggMemory failed (stb_vorbis error ", errCode, ")");
            return clip;
        }
        scope (exit) stb_vorbis_close(v);

        immutable infoV = stb_vorbis_get_info(v);
        if (infoV.channels <= 0 || infoV.sample_rate == 0)
            return clip;

        immutable uint ch = cast(uint) infoV.channels;
        immutable uint estFrames = stb_vorbis_stream_length_in_samples(v);
        size_t capFloats = cast(size_t)(estFrames > 0 ? estFrames + 1024 : 48_000) * ch;
        float* pcm = cast(float*) SDL_malloc(capFloats * float.sizeof);
        if (pcm is null) {
            err("AudioClip.loadOggMemory: SDL_malloc failed");
            return clip;
        }

        size_t totalFloats = 0;
        enum uint CHUNK_FRAMES = 4096;
        immutable size_t chunkFloats = cast(size_t) CHUNK_FRAMES * ch;
        for (;;) {
            if (totalFloats + chunkFloats > capFloats) {
                import core.stdc.string : memcpy;
                immutable size_t newCap = capFloats * 2;
                float* grown = cast(float*) SDL_malloc(newCap * float.sizeof);
                if (grown is null) {
                    SDL_free(pcm);
                    err("AudioClip.loadOggMemory: SDL_malloc grow failed");
                    return clip;
                }
                memcpy(grown, pcm, totalFloats * float.sizeof);
                SDL_free(pcm);
                pcm = grown;
                capFloats = newCap;
            }
            immutable int gotFrames = stb_vorbis_get_samples_float_interleaved(
                v, cast(int) ch, pcm + totalFloats, cast(int) chunkFloats);
            if (gotFrames <= 0)
                break;
            totalFloats += cast(size_t) gotFrames * ch;
        }

        if (totalFloats == 0) {
            SDL_free(pcm);
            return clip;
        }

        clip.spec.format = SDL_AudioFormat.SDL_AUDIO_F32LE;
        clip.spec.channels = cast(int) ch;
        clip.spec.freq = cast(int) infoV.sample_rate;
        clip.data = cast(ubyte*) pcm;
        clip.length = cast(uint)(totalFloats * float.sizeof);
        return clip;
    }

    /// Load an OGG Vorbis file from the mounted GEPK pak (if present) or disk into an F32LE `AudioClip`.
    static AudioClip loadOgg(string path) @trusted {
        import engine.assets.pak : readAssetBytes;
        AudioClip clip;
        ubyte[] bytes;
        if (!readAssetBytes(path, bytes) || bytes.length == 0) {
            err("AudioClip.loadOgg failed to read '", path, "'");
            return clip;
        }
        clip = loadOggMemory(bytes);
        if (clip.isValid())
            info("Loaded OGG: ", path, " (", clip.length, " bytes, ", clip.spec.channels, " ch, ", clip.spec.freq, " Hz)");
        return clip;
    }

    /// Load either `.ogg` or `.wav` based on file extension.
    static AudioClip loadFile(string path) {
        import std.uni : toLower;
        if (path.length >= 4) {
            immutable ext = path[$ - 4 .. $];
            if (ext == ".ogg" || ext == ".OGG" || ext.toLower == ".ogg")
                return loadOgg(path);
        }
        return loadWav(path);
    }

    bool isValid() const nothrow @nogc { return data !is null && length > 0; }

    /// Convert/resample a clip into another sample rate, channel count, and format (default 48kHz stereo F32LE).
    AudioClip convertTo(int sampleRate, int channels,
                        SDL_AudioFormat targetFormat = SDL_AudioFormat.SDL_AUDIO_F32LE) const @trusted {
        AudioClip dst;
        if (!isValid || sampleRate <= 0 || channels <= 0) return dst;

        SDL_AudioSpec dstSpec;
        dstSpec.format = targetFormat;
        dstSpec.channels = channels;
        dstSpec.freq = sampleRate;

        ubyte* dstData = null;
        int dstLen = 0;
        if (!SDL_ConvertAudioSamples(&spec, data, cast(int) length, &dstSpec, &dstData, &dstLen)
            || dstData is null || dstLen <= 0) {
            err("SDL_ConvertAudioSamples failed: ", fromStringz(SDL_GetError()));
            return dst;
        }
        dst.spec = dstSpec;
        dst.data = dstData;
        dst.length = cast(uint) dstLen;
        return dst;
    }

    /// Build a clip from interleaved float32 PCM (matches AudioEngine default format).
    /// `samples` length must be `frameCount * channels`. Copied into SDL-owned memory.
    static AudioClip fromInterleavedF32(const(float)[] samples,
                                        int sampleRate = 48000,
                                        int channels = 2) @trusted {
        AudioClip clip;
        if (samples.length == 0 || channels <= 0) {
            err("AudioClip.fromInterleavedF32: empty samples or invalid channels");
            return clip;
        }
        clip.spec.format = SDL_AudioFormat.SDL_AUDIO_F32LE;
        clip.spec.channels = channels;
        clip.spec.freq = sampleRate;
        clip.length = cast(uint)(samples.length * float.sizeof);
        clip.data = cast(ubyte*) SDL_malloc(clip.length);
        if (clip.data is null) {
            err("AudioClip.fromInterleavedF32: SDL_malloc failed");
            clip.length = 0;
            return clip;
        }
        import core.stdc.string : memcpy;
        memcpy(clip.data, samples.ptr, clip.length);
        return clip;
    }

    void destroy() @trusted nothrow @nogc {
        if (data !is null) {
            SDL_free(data);
            data = null;
            length = 0;
        }
    }
}

@("clip: invalid OGG bytes return invalid AudioClip safely")
@safe unittest {
    static immutable ubyte[4] badOgg = [0, 1, 2, 3];
    assert(!AudioClip.loadOggMemory(badOgg[]).isValid());
}
