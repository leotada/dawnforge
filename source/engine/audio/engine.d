/// Multi-voice polyphonic audio mixer (`AudioMixer`), buses, DSP, and streaming integration.
/// Re-exports `AudioClip`, `AudioEngine`, and default-device recovery helpers.
module engine.audio.engine;

import bindings.sdl3;
import core.atomic : atomicLoad, atomicOp, atomicStore, MemoryOrder;
public import engine.audio.clip : AudioClip;
public import engine.audio.recovery;
public import engine.audio.simple : AudioEngine;
import engine.audio.dsp : DspChain, processDspChain;
import engine.audio.fx : MasterLimiter, ReverbParams, StereoReverb;
import engine.audio.stream : AudioStream, PcmRingBuffer;
import engine.core.log;
import engine.core.gc : gcExcludeCurrentThread, gcIncludeCurrentThread, gcIsThreadExcluded;

@safe:

/// Exclude the calling audio or real-time streaming thread from GC STW pause handshakes.
void excludeAudioThreadFromGc() nothrow @nogc { gcExcludeCurrentThread(); }

/// Re-include the calling audio thread in GC STW pause handshakes.
void includeAudioThreadInGc() nothrow @nogc { gcIncludeCurrentThread(); }

/// Check if the calling thread is currently excluded from GC pauses.
bool isAudioThreadExcludedFromGc() nothrow @nogc { return gcIsThreadExcluded(); }

/// Bus groups for independent volume mixing and per-bus DSP processing.
enum AudioBus : ubyte {
    sfx     = 0,
    music   = 1,
    voice   = 2,
    radio   = 3,
    ambient = 4,
    ui      = 5,
    custom0 = 6,
    custom1 = 7,
}

enum uint MAX_AUDIO_BUSES = 8;

/// Generational handle identifying an active voice in `AudioMixer` (`0` = invalid).
alias VoiceId = ulong;

private enum uint MAX_AUDIO_VOICES = 64;

private struct MixerVoice {
    const(ubyte)* data = null;
    SDL_AudioFormat format = SDL_AudioFormat.SDL_AUDIO_F32LE;
    uint frameCount = 0;
    uint channels = 2;
    int  sampleRate = 48_000;
    double framePos = 0.0;

    // Optional streaming source (lock-free SPSC ring buffer).
    PcmRingBuffer* streamRing = null;
    shared(bool)* streamEof = null;
    double streamFrac = 0.0;
    float[2] streamPrev = [0.0f, 0.0f];
    float[2] streamCurr = [0.0f, 0.0f];
    bool streamPrimed = false;

    // Smoothed per-voice parameters (cur* ramps to target* per chunk to avoid zipper noise).
    float volume = 1.0f;
    float curVolume = 1.0f;
    float basePitch = 1.0f;
    float dopplerPitch = 1.0f;
    float curPitch = 1.0f;
    float pan = 0.0f; ///< -1 = full left, 0 = center, +1 = full right (stereo output only).
    float curPan = 0.0f;
    float spatialBlend = 0.0f; ///< 0 = preserve stereo, 1 = mono downmix + 3D pan.

    AudioBus bus = AudioBus.sfx;
    bool loop = false;
    bool paused = false;
    bool active = false;
    uint generation = 1;
    /// Lock-free mirror of active unpaused generation (`0` when stopped/paused), read by `isPlaying`.
    shared(uint) playingGen = 0;

    bool hasDsp = false;
    DspChain dsp;

    // Optional per-voice reverb send (< 0 inherits bus send) and anti-click fade-out state.
    float reverbSend = -1.0f;
    float fadeRemaining = 0.0f;
    float fadeDuration = 0.0f;
    float fadeStartVol = 1.0f;
    bool stopAfterFade = false;
}

/// Per-channel gains for a stereo balance pan in `[-1, 1]`.
/// Center is unity on both sides; the far side fades with a quarter-cosine
/// curve (equal-power feel, no gain boost, no clipping risk on one-shots).
void panGains(float pan, out float left, out float right) pure nothrow @nogc {
    import core.stdc.math : cosf;
    enum float HALF_PI = 1.57079632679f;
    immutable float p = pan < -1.0f ? -1.0f : (pan > 1.0f ? 1.0f : pan);
    left  = p > 0.0f ? cosf(p * HALF_PI) : 1.0f;
    right = p < 0.0f ? cosf(-p * HALF_PI) : 1.0f;
}

private struct MixerState {
    MixerVoice[MAX_AUDIO_VOICES] voices;
    float[MAX_AUDIO_BUSES] busGains = [1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f];
    float[MAX_AUDIO_BUSES] busReverbSend = 0.0f;
    DspChain[MAX_AUDIO_BUSES] busDsp;
    bool[MAX_AUDIO_BUSES] busDspEnabled;
    float[1024][MAX_AUDIO_BUSES] busAccum = 0.0f;
    float[1024] reverbAccum = 0.0f;
    float[1024] voiceScratch = 0.0f;
    StereoReverb reverb;
    MasterLimiter limiter;
    float masterGain = 1.0f;
    int outputRate = 48_000;
    int outputChannels = 2;
    bool audioThreadExcluded = false;
    shared(ulong) callbackTicks = 0;
}

private float readSampleNorm(const(ubyte)* data, SDL_AudioFormat fmt,
                           uint frame, uint ch, uint channels) nothrow @nogc @trusted {
    immutable size_t idx = cast(size_t) frame * channels + ch;
    if (fmt == SDL_AudioFormat.SDL_AUDIO_S16LE) {
        return (cast(const(short)*) data)[idx] * (1.0f / 32768.0f);
    }
    return (cast(const(float)*) data)[idx];
}

/// Free the slot. The generation changes whichever way the voice ends, so its `VoiceId` cannot reach the next one.
private void resetVoice(ref MixerVoice v) nothrow @nogc {
    atomicStore!(MemoryOrder.rel)(v.playingGen, 0u);
    v.active = false;
    v.generation++;
    if (v.generation == 0) v.generation = 1;
    v.data = null;
    v.streamRing = null;
    v.streamEof = null;
    v.streamPrimed = false;
    v.hasDsp = false;
    v.reverbSend = -1.0f;
    v.fadeRemaining = 0.0f;
    v.fadeDuration = 0.0f;
    v.stopAfterFade = false;
}

private void mixVoicesInto(ref MixerState state, float[] outInterleaved, uint outFrames) nothrow @nogc @trusted {
    immutable uint outCh = state.outputChannels > 0 ? cast(uint) state.outputChannels : 2;
    immutable size_t needed = cast(size_t) outFrames * outCh;
    if (outInterleaved.length < needed || needed > 1024 || outFrames == 0)
        return;

    outInterleaved[0 .. needed] = 0.0f;
    immutable bool reverbOn = state.reverb.params.enabled;
    if (reverbOn)
        state.reverbAccum[0 .. needed] = 0.0f;
    bool anyReverb = false;

    bool[MAX_AUDIO_BUSES] busActive = false;
    foreach (bi; 0 .. MAX_AUDIO_BUSES) {
        if (state.busDspEnabled[bi])
            state.busAccum[bi][0 .. needed] = 0.0f;
    }

    immutable float invFrames = 1.0f / cast(float) outFrames;
    immutable float chunkSec = cast(float) outFrames / cast(float)(state.outputRate > 0 ? state.outputRate : 48_000);

    foreach (vi; 0 .. MAX_AUDIO_VOICES) {
        auto v = &state.voices[vi];
        immutable bool isStream = v.streamRing !is null;
        if (!v.active || v.paused) continue;
        if (!isStream && (v.data is null || v.frameCount == 0)) continue;

        if (v.stopAfterFade) {
            if (v.fadeRemaining <= chunkSec || v.fadeDuration <= 1e-5f) {
                v.volume = 0.0f;
            } else {
                v.fadeRemaining -= chunkSec;
                v.volume = v.fadeStartVol * (v.fadeRemaining / v.fadeDuration);
            }
        }

        immutable uint busIdx = v.bus < MAX_AUDIO_BUSES ? v.bus : 0;
        if (!busActive[busIdx]) {
            if (!state.busDspEnabled[busIdx])
                state.busAccum[busIdx][0 .. needed] = 0.0f;
            busActive[busIdx] = true;
        }

        immutable float sendAmt = reverbOn
            ? (v.reverbSend >= 0.0f ? v.reverbSend : state.busReverbSend[busIdx])
            : 0.0f;
        immutable bool useVoiceBuf = v.hasDsp || sendAmt > 0.001f;
        float[] targetBuf = useVoiceBuf
            ? state.voiceScratch[0 .. needed]
            : state.busAccum[busIdx][0 .. needed];
        if (useVoiceBuf)
            targetBuf[0 .. needed] = 0.0f;

        immutable float busG = state.busGains[busIdx];
        immutable float volStart = v.curVolume * busG;
        immutable float volEnd = v.volume * busG;
        immutable float volStep = (volEnd - volStart) * invFrames;

        immutable float targetPitch = v.basePitch * v.dopplerPitch;
        immutable float clampedTargetPitch = targetPitch > 0.01f ? targetPitch : 0.01f;
        immutable float pitchStart = v.curPitch > 0.01f ? v.curPitch : clampedTargetPitch;
        immutable float pitchStep = (clampedTargetPitch - pitchStart) * invFrames;

        immutable float panStart = v.curPan;
        immutable float panStep = (v.pan - panStart) * invFrames;

        immutable uint srcCh = v.channels > 0 ? v.channels : 1;
        immutable double rateRatio = cast(double) v.sampleRate / cast(double) state.outputRate;
        immutable float sb = v.spatialBlend < 0.0f ? 0.0f : (v.spatialBlend > 1.0f ? 1.0f : v.spatialBlend);

        float curVol = volStart;
        float curP = pitchStart;
        float curPanVal = panStart;

        if (isStream) {
            // Read before popping: the producer sets it after its last push.
            immutable bool eof = v.streamEof !is null && atomicLoad!(MemoryOrder.acq)(*v.streamEof);
            if (!v.streamPrimed) {
                if (v.streamRing.popFrame(v.streamPrev)) {
                    if (!v.streamRing.popFrame(v.streamCurr))
                        v.streamCurr = v.streamPrev;
                    v.streamFrac = 0.0;
                    v.streamPrimed = true;
                } else {
                    if (eof) {
                        resetVoice(*v);
                    }
                    continue;
                }
            }

            foreach (f; 0 .. outFrames) {
                immutable double step = rateRatio * cast(double) curP;
                v.streamFrac += step;
                while (v.streamFrac >= 1.0) {
                    float[2] nextFrame = void;
                    if (v.streamRing.popFrame(nextFrame)) {
                        v.streamPrev = v.streamCurr;
                        v.streamCurr = nextFrame;
                        v.streamFrac -= 1.0;
                    } else {
                        if (eof) {
                            resetVoice(*v);
                        }
                        v.streamFrac = 1.0;
                        break;
                    }
                }
                if (!v.active) break;

                float panL = 1.0f, panR = 1.0f;
                if (outCh == 2) panGains(curPanVal, panL, panR);

                immutable float frac = cast(float) v.streamFrac;
                immutable float sL = v.streamPrev[0] + (v.streamCurr[0] - v.streamPrev[0]) * frac;
                immutable float sR = srcCh > 1
                    ? (v.streamPrev[1] + (v.streamCurr[1] - v.streamPrev[1]) * frac)
                    : sL;
                immutable float mono = (sL + sR) * 0.5f;

                foreach (c; 0 .. outCh) {
                    immutable float raw = c == 0 ? sL : sR;
                    immutable float sample = raw + (mono - raw) * sb;
                    immutable float cg = outCh == 2 ? (c == 0 ? panL : panR) : 1.0f;
                    targetBuf[cast(size_t) f * outCh + c] += sample * curVol * cg;
                }

                curVol += volStep;
                curP += pitchStep;
                curPanVal += panStep;
            }
        } else {
            foreach (f; 0 .. outFrames) {
                if (v.framePos >= cast(double) v.frameCount) {
                    if (v.loop) {
                        while (v.framePos >= cast(double) v.frameCount) {
                            v.framePos -= cast(double) v.frameCount;
                        }
                    } else {
                        resetVoice(*v);
                        break;
                    }
                }

                immutable uint f0 = cast(uint) v.framePos;
                immutable float frac = cast(float)(v.framePos - cast(double) f0);
                uint f1 = f0 + 1;
                if (f1 >= v.frameCount) {
                    f1 = v.loop ? 0 : (v.frameCount - 1);
                }

                float panL = 1.0f, panR = 1.0f;
                if (outCh == 2) panGains(curPanVal, panL, panR);

                immutable float s0L = readSampleNorm(v.data, v.format, f0, 0, srcCh);
                immutable float s1L = readSampleNorm(v.data, v.format, f1, 0, srcCh);
                immutable float vL = s0L + (s1L - s0L) * frac;

                float vR = vL;
                if (srcCh > 1) {
                    immutable float s0R = readSampleNorm(v.data, v.format, f0, 1, srcCh);
                    immutable float s1R = readSampleNorm(v.data, v.format, f1, 1, srcCh);
                    vR = s0R + (s1R - s0R) * frac;
                }
                immutable float mono = (vL + vR) * 0.5f;

                foreach (c; 0 .. outCh) {
                    immutable float raw = c == 0 ? vL : vR;
                    immutable float sample = raw + (mono - raw) * sb;
                    immutable float cg = outCh == 2 ? (c == 0 ? panL : panR) : 1.0f;
                    targetBuf[cast(size_t) f * outCh + c] += sample * curVol * cg;
                }

                v.framePos += rateRatio * cast(double) curP;
                curVol += volStep;
                curP += pitchStep;
                curPanVal += panStep;
            }
        }

        if (v.active) {
            v.curVolume = v.volume;
            v.curPitch = clampedTargetPitch;
            v.curPan = v.pan;
            if (v.stopAfterFade && v.volume <= 0.0001f)
                resetVoice(*v);
        }

        if (useVoiceBuf) {
            if (v.hasDsp)
                processDspChain(v.dsp, targetBuf, outFrames, outCh, true);
            foreach (i; 0 .. needed)
                state.busAccum[busIdx][i] += targetBuf[i];
            if (sendAmt > 0.001f) {
                immutable float s = sendAmt > 1.0f ? 1.0f : sendAmt;
                foreach (i; 0 .. needed)
                    state.reverbAccum[i] += targetBuf[i] * s;
                anyReverb = true;
            }
        }
    }

    // Apply per-bus DSP chains and sum active buses into master output.
    foreach (bi; 0 .. MAX_AUDIO_BUSES) {
        immutable bool activeBus = busActive[bi];
        immutable bool dspOn = state.busDspEnabled[bi];
        if (!activeBus && !dspOn)
            continue;
        if (dspOn)
            processDspChain(state.busDsp[bi], state.busAccum[bi][0 .. needed], outFrames, outCh, activeBus);
        foreach (i; 0 .. needed)
            outInterleaved[i] += state.busAccum[bi][i];
    }

    // Shared stereo reverb return (keeps tail alive even when sends pause briefly).
    if (reverbOn && (anyReverb || state.reverb.params.wetLevel > 0.001f)) {
        state.reverb.process(state.reverbAccum[0 .. needed], outFrames, outCh);
        foreach (i; 0 .. needed)
            outInterleaved[i] += state.reverbAccum[i];
    }

    // Master soft-limiter prevents harsh digital clipping on chaotic mixes.
    state.limiter.process(outInterleaved[0 .. needed], outFrames, outCh, state.outputRate);
}

private extern(C) void mixerStreamCallback(
    void* userdata,
    SDL_AudioStream* stream,
    int additionalAmount,
    int totalAmount
) nothrow @nogc @trusted {
    if (userdata is null || stream is null || additionalAmount <= 0) return;
    auto state = cast(MixerState*) userdata;
    if (!state.audioThreadExcluded) {
        excludeAudioThreadFromGc();
        state.audioThreadExcluded = true;
    }
    atomicOp!"+="(state.callbackTicks, 1UL);
    immutable uint ch = state.outputChannels > 0 ? cast(uint) state.outputChannels : 2;
    immutable uint bytesPerFrame = ch * cast(uint) float.sizeof;
    if (bytesPerFrame == 0) return;

    float[1024] scratch = void;
    immutable uint maxFramesPerChunk = cast(uint)(scratch.length / ch);
    int remainingBytes = additionalAmount;

    while (remainingBytes > 0) {
        uint frames = cast(uint)(remainingBytes / bytesPerFrame);
        if (frames == 0) frames = 1;
        if (frames > maxFramesPerChunk) frames = maxFramesPerChunk;

        immutable uint sampleCount = frames * ch;
        mixVoicesInto(*state, scratch[0 .. sampleCount], frames);
        SDL_PutAudioStreamData(stream, scratch.ptr, cast(int)(sampleCount * float.sizeof));
        remainingBytes -= cast(int)(frames * bytesPerFrame);
    }
}

/// Multi-voice polyphonic audio mixer (32 simultaneous voices, loop, pitch, SFX/Music buses)
/// driven asynchronously by an SDL3 audio stream callback with mutex locking.
/// Callers must keep played `AudioClip` buffers valid until the voice stops or `stopAll()` is called.
struct AudioMixer {
    private SDL_AudioStream* stream;
    private MixerState* state;
    private AudioRecoveryState recovery;
    private bool _ready;

    @disable this(this);

    /// Open a real-time polyphonic mixer on the default playback device.
    static AudioMixer create(int sampleRate = 48_000, int channels = 2) @trusted {
        import core.stdc.stdlib : calloc, free;

        AudioMixer m;
        auto st = cast(MixerState*) calloc(1, MixerState.sizeof);
        if (st is null) {
            err("AudioMixer: out of memory");
            return m;
        }
        *st = MixerState.init;
        st.outputRate = sampleRate > 0 ? sampleRate : 48_000;
        st.outputChannels = channels > 0 ? channels : 2;
        foreach (i; 0 .. MAX_AUDIO_VOICES) st.voices[i].generation = 1;

        m.stream = openDefaultAudioStream(st.outputRate, st.outputChannels, &mixerStreamCallback, st);
        if (m.stream is null) { free(st); return m; }
        m.state = st;
        m.recovery.lastEventSeq = audioPlaybackEventSeq();
        m._ready = true;
        info("AudioMixer online: ", st.outputRate, "Hz, ", st.outputChannels, " ch, ",
             MAX_AUDIO_VOICES, " voices (driver=", currentAudioDriverName(), ")");
        return m;
    }

    bool isReady() const nothrow @nogc { return _ready && state !is null; }
    bool hasState() const nothrow @nogc { return state !is null; }
    uint reopenCount() const nothrow @nogc { return recovery.reopenCount; }

    /// Reopen the default playback stream while preserving mixer state and master gain.
    bool reopenDefault(bool resetSubsystem = false) @trusted nothrow @nogc {
        if (state is null) return false;
        if (stream !is null) { SDL_DestroyAudioStream(stream); stream = null; }
        state.audioThreadExcluded = false;
        atomicStore!(MemoryOrder.rel)(state.callbackTicks, 0UL);
        stream = reopenDefaultAudioStream(null, recovery, state.outputRate, state.outputChannels, &mixerStreamCallback, state, state.masterGain, resetSubsystem);
        _ready = stream !is null;
        return _ready;
    }

    /// Poll playback events, device state, and callback heartbeat; returns `true` if reopened.
    bool update(double dt) @trusted nothrow @nogc {
        if (state is null) return false;
        immutable ticks = atomicLoad!(MemoryOrder.acq)(state.callbackTicks);
        final switch (pollAudioRecovery(recovery, stream, _ready, ticks, dt)) {
            case AudioRecoveryAction.none:        return false;
            case AudioRecoveryAction.resume:      if (stream !is null) SDL_ResumeAudioStreamDevice(stream); return false;
            case AudioRecoveryAction.reopen:      return reopenDefault(false);
            case AudioRecoveryAction.reopenReset: return reopenDefault(true);
        }
    }

    private bool resolveVoice(VoiceId id, out uint idx, out uint gen) const nothrow @nogc pure {
        if (id == 0) return false;
        idx = cast(uint)(id & 0xFFFF_FFFFu) - 1u;
        gen = cast(uint)(id >> 32);
        return idx < MAX_AUDIO_VOICES;
    }

    /// Start playing `clip` on a free voice slot. Returns a `VoiceId` (or `0` if full/unsupported).
    VoiceId play(
        ref const AudioClip clip,
        AudioBus bus = AudioBus.sfx,
        float volume = 1.0f,
        float pitch = 1.0f,
        bool loop = false,
        float pan = 0.0f,
        float spatialBlend = 0.0f
    ) @trusted nothrow @nogc {
        if (!isReady || !clip.isValid) return 0;
        if (clip.spec.format != SDL_AudioFormat.SDL_AUDIO_F32LE
            && clip.spec.format != SDL_AudioFormat.SDL_AUDIO_S16LE) {
            return 0;
        }
        if (clip.spec.channels <= 0 || clip.spec.freq <= 0) return 0;

        immutable uint sampleBytes = clip.spec.format == SDL_AudioFormat.SDL_AUDIO_S16LE ? 2 : 4;
        immutable uint bytesPerFrame = sampleBytes * cast(uint) clip.spec.channels;
        if (bytesPerFrame == 0) return 0;
        immutable uint frames = clip.length / bytesPerFrame;
        if (frames == 0) return 0;

        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);

        foreach (uint i; 0 .. MAX_AUDIO_VOICES) {
            if (!state.voices[i].active) {
                auto v = &state.voices[i];
                immutable uint gen = v.generation == 0 ? 1 : v.generation;
                immutable float vol = volume < 0 ? 0 : volume;
                immutable float bp = pitch > 0.01f ? pitch : 0.01f;
                immutable float clPan = pan < -1.0f ? -1.0f : (pan > 1.0f ? 1.0f : pan);

                v.data = clip.data;
                v.format = clip.spec.format;
                v.frameCount = frames;
                v.channels = cast(uint) clip.spec.channels;
                v.sampleRate = clip.spec.freq;
                v.framePos = 0.0;
                v.streamRing = null;
                v.streamEof = null;
                v.streamPrimed = false;
                v.volume = vol;
                v.curVolume = vol;
                v.basePitch = bp;
                v.dopplerPitch = 1.0f;
                v.curPitch = bp;
                v.pan = clPan;
                v.curPan = clPan;
                v.spatialBlend = spatialBlend < 0 ? 0 : (spatialBlend > 1 ? 1 : spatialBlend);
                v.bus = bus;
                v.loop = loop;
                v.paused = false;
                v.hasDsp = false;
                v.reverbSend = -1.0f;
                v.fadeRemaining = 0.0f;
                v.fadeDuration = 0.0f;
                v.stopAfterFade = false;
                v.generation = gen;
                v.active = true;
                atomicStore!(MemoryOrder.rel)(v.playingGen, gen);
                return (cast(VoiceId) gen << 32) | cast(VoiceId)(i + 1);
            }
        }
        return 0;
    }

    /// Start playing a compressed `AudioStream` on a free voice slot.
    /// Caller must keep `streamSource` alive and call `streamSource.pump()` periodically.
    VoiceId playStream(
        ref AudioStream streamSource,
        AudioBus bus = AudioBus.music,
        float volume = 1.0f,
        float pitch = 1.0f,
        float pan = 0.0f,
        float spatialBlend = 0.0f
    ) @trusted nothrow @nogc {
        if (!isReady || !streamSource.isValid()) return 0;

        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);

        foreach (uint i; 0 .. MAX_AUDIO_VOICES) {
            if (!state.voices[i].active) {
                auto v = &state.voices[i];
                immutable uint gen = v.generation == 0 ? 1 : v.generation;
                immutable float vol = volume < 0 ? 0 : volume;
                immutable float bp = pitch > 0.01f ? pitch : 0.01f;
                immutable float clPan = pan < -1.0f ? -1.0f : (pan > 1.0f ? 1.0f : pan);

                v.data = null;
                v.format = SDL_AudioFormat.SDL_AUDIO_F32LE;
                v.frameCount = 0;
                v.channels = cast(uint) streamSource.channels();
                v.sampleRate = streamSource.sampleRate();
                v.framePos = 0.0;
                v.streamRing = &streamSource._ring;
                v.streamEof = &streamSource._eof;
                v.streamFrac = 0.0;
                v.streamPrimed = false;
                v.volume = vol;
                v.curVolume = vol;
                v.basePitch = bp;
                v.dopplerPitch = 1.0f;
                v.curPitch = bp;
                v.pan = clPan;
                v.curPan = clPan;
                v.spatialBlend = spatialBlend < 0 ? 0 : (spatialBlend > 1 ? 1 : spatialBlend);
                v.bus = bus;
                v.loop = false;
                v.paused = false;
                v.hasDsp = false;
                v.reverbSend = -1.0f;
                v.fadeRemaining = 0.0f;
                v.fadeDuration = 0.0f;
                v.stopAfterFade = false;
                v.generation = gen;
                v.active = true;
                atomicStore!(MemoryOrder.rel)(v.playingGen, gen);
                return (cast(VoiceId) gen << 32) | cast(VoiceId)(i + 1);
            }
        }
        return 0;
    }

    /// Fade a voice smoothly to zero and release its slot (anti-click stop).
    void fadeOut(VoiceId id, float seconds = 0.015f) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        if (seconds <= 0.001f) { stop(id); return; }
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) {
            v.fadeStartVol = v.curVolume > v.volume ? v.curVolume : v.volume;
            v.fadeDuration = seconds;
            v.fadeRemaining = seconds;
            v.stopAfterFade = true;
        }
    }

    /// Set the shared reverb send amount (`0..1`) for an entire bus.
    void setBusReverbSend(AudioBus bus, float send) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        state.busReverbSend[bus] = send < 0.0f ? 0.0f : (send > 1.0f ? 1.0f : send);
        SDL_UnlockAudioStream(stream);
    }

    /// Override reverb send (`0..1`) for a single voice.
    void setVoiceReverbSend(VoiceId id, float send) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen)
            v.reverbSend = send < 0.0f ? 0.0f : (send > 1.0f ? 1.0f : send);
    }

    /// Revert a voice to inherit its bus's reverb send level.
    void clearVoiceReverbSend(VoiceId id) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) v.reverbSend = -1.0f;
    }

    /// Update the shared stereo reverb send parameters.
    void setReverbParams(in ReverbParams params) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        state.reverb.setParams(params);
        SDL_UnlockAudioStream(stream);
    }

    /// Enable or disable the master soft-limiter.
    void setLimiterEnabled(bool enabled) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        state.limiter.enabled = enabled;
        SDL_UnlockAudioStream(stream);
    }

    /// Stop a single voice immediately.
    void stop(VoiceId id) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) {
            resetVoice(*v);
        }
    }

    void setPaused(VoiceId id, bool paused) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) {
            v.paused = paused;
            atomicStore!(MemoryOrder.rel)(v.playingGen, paused ? 0u : gen);
        }
    }

    void setVolume(VoiceId id, float volume) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) v.volume = volume < 0 ? 0 : volume;
    }

    void setPitch(VoiceId id, float pitch) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) v.basePitch = pitch > 0.01f ? pitch : 0.01f;
    }

    /// Set the Doppler pitch multiplier (multiplied with `basePitch`) for a voice.
    void setDopplerPitch(VoiceId id, float dopplerPitch) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen)
            v.dopplerPitch = dopplerPitch > 0.01f ? dopplerPitch : 0.01f;
    }

    void setSpatialBlend(VoiceId id, float spatialBlend) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen)
            v.spatialBlend = spatialBlend < 0.0f ? 0.0f : (spatialBlend > 1.0f ? 1.0f : spatialBlend);
    }

    /// Attach or replace a per-voice real-time DSP chain.
    void setVoiceDsp(VoiceId id, in DspChain chain) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) {
            v.dsp = chain;
            v.hasDsp = true;
        }
    }

    void clearVoiceDsp(VoiceId id) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen)
            v.hasDsp = false;
    }

    /// Attach or replace a real-time DSP chain for an entire `AudioBus` (e.g., `DspChain.vhfRadio()`).
    void setBusDsp(AudioBus bus, in DspChain chain) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        state.busDsp[bus] = chain;
        state.busDspEnabled[bus] = true;
        SDL_UnlockAudioStream(stream);
    }

    void clearBusDsp(AudioBus bus) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        state.busDspEnabled[bus] = false;
        SDL_UnlockAudioStream(stream);
    }

    /// Set stereo pan for a voice: `-1` full left, `0` center, `+1` full right.
    /// Mono sources are placed in the stereo field; stereo sources get balance.
    /// Values are clamped; has no effect on non-stereo mixer outputs.
    void setPan(VoiceId id, float pan) @trusted nothrow @nogc {
        if (!isReady) return;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        auto v = &state.voices[idx];
        if (v.active && v.generation == gen) v.pan = pan < -1.0f ? -1.0f : (pan > 1.0f ? 1.0f : pan);
    }

    bool isPlaying(VoiceId id) const @trusted nothrow @nogc {
        if (!isReady) return false;
        uint idx, gen;
        if (!resolveVoice(id, idx, gen)) return false;
        return atomicLoad!(MemoryOrder.acq)(state.voices[idx].playingGen) == gen;
    }

    /// Set overall master hardware output gain (default `1.0`).
    bool setMasterGain(float gain) @trusted nothrow @nogc {
        if (!isReady) return false;
        immutable float g = gain < 0 ? 0 : gain;
        state.masterGain = g;
        return SDL_SetAudioStreamGain(stream, g);
    }

    float masterGain() const @trusted nothrow @nogc {
        if (!isReady) return 0.0f;
        return SDL_GetAudioStreamGain(cast(SDL_AudioStream*) stream);
    }

    /// Set volume multiplier for an entire bus (`AudioBus.sfx` or `AudioBus.music`).
    void setBusGain(AudioBus bus, float gain) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        state.busGains[bus] = gain < 0 ? 0 : gain;
        SDL_UnlockAudioStream(stream);
    }

    float busGain(AudioBus bus) const nothrow @nogc {
        if (state is null) return 0.0f;
        return () @trusted { return state.busGains[bus]; }();
    }

    void stopBus(AudioBus bus) @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        foreach (i; 0 .. MAX_AUDIO_VOICES) {
            if (state.voices[i].active && state.voices[i].bus == bus) {
                resetVoice(state.voices[i]);
            }
        }
        SDL_UnlockAudioStream(stream);
    }

    void stopAll() @trusted nothrow @nogc {
        if (!isReady) return;
        SDL_LockAudioStream(stream);
        foreach (i; 0 .. MAX_AUDIO_VOICES) {
            if (state.voices[i].active) {
                resetVoice(state.voices[i]);
            }
        }
        SDL_UnlockAudioStream(stream);
        SDL_ClearAudioStream(stream);
    }

    uint activeVoiceCount() @trusted nothrow @nogc {
        if (!isReady) return 0;
        SDL_LockAudioStream(stream);
        scope(exit) SDL_UnlockAudioStream(stream);
        uint count = 0;
        foreach (i; 0 .. MAX_AUDIO_VOICES) {
            if (state.voices[i].active) count++;
        }
        return count;
    }

    void destroy() @trusted nothrow @nogc {
        import core.stdc.stdlib : free;
        if (stream !is null) {
            SDL_DestroyAudioStream(stream);
            stream = null;
        }
        if (state !is null) {
            free(state);
            state = null;
        }
        _ready = false;
    }

    ~this() @trusted nothrow @nogc { destroy(); }
}

unittest {
    // Verify thread exclusion calls are safe no-ops or active depending on runtime
    excludeAudioThreadFromGc();
    includeAudioThreadInGc();

    // Verify pure software mixer math (polyphonic mix, bus gain, loop wrap, one-shot completion)
    auto st = new MixerState;
    st.limiter.enabled = false;
    st.outputRate = 48_000;
    st.outputChannels = 2;
    st.busGains[AudioBus.sfx] = 0.5f;
    st.busGains[AudioBus.music] = 0.25f;

    static immutable float[8] clipA = [0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f];
    static immutable short[4] clipB = [16384, -16384, 16384, -16384]; // +/- 0.5 in S16LE

    static MixerVoice makeClipVoice(const(ubyte)* data, SDL_AudioFormat fmt, uint frames,
                                    uint ch, AudioBus bus, bool loop, float pan = 0.0f) nothrow @nogc @trusted {
        MixerVoice v;
        v.data = data;
        v.format = fmt;
        v.frameCount = frames;
        v.channels = ch;
        v.sampleRate = 48_000;
        v.bus = bus;
        v.loop = loop;
        v.pan = pan;
        v.curPan = pan;
        v.active = true;
        return v;
    }

    () @trusted {
        st.voices[0] = makeClipVoice(cast(const(ubyte)*) clipA.ptr, SDL_AudioFormat.SDL_AUDIO_F32LE, 4, 2, AudioBus.sfx, false);
        st.voices[1] = makeClipVoice(cast(const(ubyte)*) clipB.ptr, SDL_AudioFormat.SDL_AUDIO_S16LE, 2, 2, AudioBus.music, true);
    }();
    float[12] outBuf = 0.0f;
    () @trusted {
        mixVoicesInto(*st, outBuf[], 6);
    }();
    // Frame 0: L = 0.4*0.5 + 0.5*0.25 = 0.325; R = 0.4*0.5 - 0.5*0.25 = 0.075
    assert(outBuf[0] > 0.32f && outBuf[0] < 0.33f);
    assert(outBuf[1] > 0.07f && outBuf[1] < 0.08f);
    // Voice 0 (4 frames, non-looping) finished; Voice 1 (2 frames, looping) kept running
    assert(!st.voices[0].active);
    assert(st.voices[1].active);

    // Pan: mono source, hard right silences left, center keeps unity.
    static immutable float[4] mono = [1.0f, 1.0f, 1.0f, 1.0f];
    auto sp = new MixerState;
    sp.limiter.enabled = false;
    sp.outputRate = 48_000;
    sp.outputChannels = 2;
    () @trusted {
        sp.voices[0] = makeClipVoice(cast(const(ubyte)*) mono.ptr, SDL_AudioFormat.SDL_AUDIO_F32LE, 4, 1, AudioBus.sfx, false, 1.0f);
    }();
    float[4] pb = 0.0f;
    () @trusted { mixVoicesInto(*sp, pb[], 2); }();
    assert(pb[0] < 0.001f && pb[1] > 0.999f);
    sp.voices[0].active = true; sp.voices[0].framePos = 0; sp.voices[0].pan = 0.0f; sp.voices[0].curPan = 0.0f;
    () @trusted { mixVoicesInto(*sp, pb[], 2); }();
    assert(pb[0] > 0.999f && pb[1] > 0.999f);

    // Radio bus DSP + stream ring buffer mixing (zero GC).
    auto sr = new MixerState;
    sr.outputRate = 48_000;
    sr.outputChannels = 2;
    sr.busDsp[AudioBus.radio] = DspChain.vhfRadio(48_000);
    sr.busDspEnabled[AudioBus.radio] = true;

    PcmRingBuffer ring;
    assert(ring.init(1, 64));
    float[16] tone;
    foreach (i; 0 .. 16)
        tone[i] = 0.5f;
    assert(ring.pushFrames(tone.ptr, 16) == 16);
    shared bool eofFlag = true;
    () @trusted {
        sr.voices[0].streamRing = &ring;
        sr.voices[0].streamEof = &eofFlag;
        sr.voices[0].channels = 1;
        sr.voices[0].sampleRate = 48_000;
        sr.voices[0].bus = AudioBus.radio;
        sr.voices[0].active = true;
        float[16] mixOut = 0.0f;
        mixVoicesInto(*sr, mixOut[], 8);
        assert(mixOut[0] != 0.0f);
    }();

    // fadeOut drives a looping voice to silence and frees its slot.
    auto sf = new MixerState;
    sf.limiter.enabled = false;
    sf.outputRate = 48_000;
    sf.outputChannels = 2;
    () @trusted {
        sf.voices[0] = makeClipVoice(cast(const(ubyte)*) mono.ptr, SDL_AudioFormat.SDL_AUDIO_F32LE, 4, 1, AudioBus.sfx, true);
    }();
    sf.voices[0].fadeStartVol = 1.0f;
    sf.voices[0].fadeDuration = 0.01f;
    sf.voices[0].fadeRemaining = 0.01f;
    sf.voices[0].stopAfterFade = true;
    float[1024] fb = 0.0f;
    () @trusted {
        mixVoicesInto(*sf, fb[], 512);
    }();
    assert(!sf.voices[0].active);
}

@("mixer: a voice that ends keeps its last DSP samples and invalidates its id")
unittest {
    static float energy(bool dsp, uint frames) @trusted {
        auto st = new MixerState;
        auto buf = new float[frames * 2];
        buf[] = 0.5f;
        auto v = &st.voices[0];
        v.data = cast(const(ubyte)*) buf.ptr;
        v.frameCount = frames;
        v.active = true;
        v.hasDsp = dsp;
        float acc = 0;
        auto o = new float[1024];
        foreach (_; 0 .. 4) {
            mixVoicesInto(*st, o, 512);
            foreach (x; o) acc += x < 0 ? -x : x;
        }
        assert(!v.active && v.generation == 2);
        return acc;
    }
    import std.math : abs;
    foreach (n; [300u, 700u])
        assert(abs(energy(true, n) - energy(false, n)) < 0.01f);
}
