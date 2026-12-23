/// Real-time POD master soft-limiter and compact stereo Schroeder/Freeverb reverb
/// for `AudioMixer`. All processing is `@safe nothrow @nogc` with zero heap allocations.
module engine.audio.fx;

import core.stdc.math : expf, tanhf;
import engine.core.pod : isPod;

@safe:

/// Parameters controlling the mixer's shared stereo reverb send.
struct ReverbParams {
    bool enabled = false;
    float roomSize = 0.50f;   ///< 0..1 feedback decay factor.
    float damping = 0.45f;    ///< 0..1 high-frequency damping inside comb filters.
    float width = 0.80f;      ///< 0..1 stereo spread between L and R wet channels.
    float wetLevel = 0.25f;   ///< 0..1 wet return gain.

    static ReverbParams off() pure nothrow @nogc {
        return ReverbParams.init;
    }

    static ReverbParams openField() pure nothrow @nogc {
        return ReverbParams(true, 0.30f, 0.65f, 0.90f, 0.12f);
    }

    static ReverbParams urbanCanyon() pure nothrow @nogc {
        return ReverbParams(true, 0.62f, 0.42f, 0.85f, 0.26f);
    }

    static ReverbParams alley() pure nothrow @nogc {
        return ReverbParams(true, 0.56f, 0.35f, 0.60f, 0.34f);
    }

    static ReverbParams interior() pure nothrow @nogc {
        return ReverbParams(true, 0.38f, 0.58f, 0.70f, 0.20f);
    }

    static ReverbParams storm() pure nothrow @nogc {
        return ReverbParams(true, 0.74f, 0.50f, 1.00f, 0.28f);
    }
}

static assert(isPod!ReverbParams);

private enum uint NUM_COMBS = 4;
private enum uint NUM_ALLPASS = 2;
private enum uint STEREO_SPREAD = 23;

// Classic Freeverb-derived prime-ish lengths (48 kHz friendly, ~48 KB total for L+R).
private enum uint[NUM_COMBS] COMB_LEN_L = [1116, 1188, 1277, 1356];
private enum uint[NUM_COMBS] COMB_LEN_R = [1116 + STEREO_SPREAD, 1188 + STEREO_SPREAD,
                                           1277 + STEREO_SPREAD, 1356 + STEREO_SPREAD];
private enum uint[NUM_ALLPASS] AP_LEN_L = [556, 441];
private enum uint[NUM_ALLPASS] AP_LEN_R = [556 + STEREO_SPREAD, 441 + STEREO_SPREAD];

private enum uint MAX_COMB_LEN = 1356 + STEREO_SPREAD;
private enum uint MAX_AP_LEN = 556 + STEREO_SPREAD;

private struct CombFilter {
    float[MAX_COMB_LEN] buf = 0.0f;
    uint len = 1000;
    uint idx = 0;
    float filterStore = 0.0f;

    float process(float input, float feedback, float damp1, float damp2) pure nothrow @nogc {
        immutable uint safeLen = (len > 0 && len <= MAX_COMB_LEN) ? len : MAX_COMB_LEN;
        immutable uint pos = idx < safeLen ? idx : 0;
        immutable float output = buf[pos];
        filterStore = output * damp2 + filterStore * damp1;
        buf[pos] = input + filterStore * feedback;
        idx = (pos + 1 == safeLen) ? 0 : (pos + 1);
        return output;
    }

    void clear() pure nothrow @nogc {
        buf[] = 0.0f;
        idx = 0;
        filterStore = 0.0f;
    }
}

private struct AllpassFilter {
    float[MAX_AP_LEN] buf = 0.0f;
    uint len = 441;
    uint idx = 0;

    float process(float input) pure nothrow @nogc {
        immutable uint safeLen = (len > 0 && len <= MAX_AP_LEN) ? len : MAX_AP_LEN;
        immutable uint pos = idx < safeLen ? idx : 0;
        immutable float bufOut = buf[pos];
        immutable float output = -input + bufOut;
        buf[pos] = input + bufOut * 0.5f;
        idx = (pos + 1 == safeLen) ? 0 : (pos + 1);
        return output;
    }

    void clear() pure nothrow @nogc {
        buf[] = 0.0f;
        idx = 0;
    }
}

/// Compact fixed-memory stereo reverb bus processor (zero heap allocations).
struct StereoReverb {
    ReverbParams params;
    CombFilter[NUM_COMBS] combL;
    CombFilter[NUM_COMBS] combR;
    AllpassFilter[NUM_ALLPASS] apL;
    AllpassFilter[NUM_ALLPASS] apR;
    private bool initialized = false;

    void initLines() pure nothrow @nogc {
        foreach (i; 0 .. NUM_COMBS) {
            combL[i].len = COMB_LEN_L[i];
            combR[i].len = COMB_LEN_R[i];
        }
        foreach (i; 0 .. NUM_ALLPASS) {
            apL[i].len = AP_LEN_L[i];
            apR[i].len = AP_LEN_R[i];
        }
        initialized = true;
    }

    void setParams(in ReverbParams next) pure nothrow @nogc {
        if (!initialized)
            initLines();
        if (!next.enabled && params.enabled)
            clear();
        params = next;
    }

    void clear() pure nothrow @nogc {
        foreach (ref c; combL) c.clear();
        foreach (ref c; combR) c.clear();
        foreach (ref a; apL) a.clear();
        foreach (ref a; apR) a.clear();
    }

    /// Process `interleaved` wet-send buffer in place, outputting scaled stereo reverb return.
    void process(scope float[] interleaved, uint frames, uint channels) pure nothrow @nogc {
        if (!params.enabled || channels == 0 || frames == 0)
            return;
        if (!initialized)
            initLines();
        immutable size_t count = cast(size_t) frames * channels;
        if (interleaved.length < count)
            return;

        immutable float room = clamp01(params.roomSize) * 0.28f + 0.68f; // [0.68 .. 0.96]
        immutable float damp1 = clamp01(params.damping) * 0.45f;
        immutable float damp2 = 1.0f - damp1;
        immutable float wet = clamp01(params.wetLevel) * 0.85f;
        immutable float w = clamp01(params.width);
        immutable float wet1 = wet * (w * 0.5f + 0.5f);
        immutable float wet2 = wet * ((1.0f - w) * 0.5f);

        foreach (f; 0 .. frames) {
            immutable size_t base = cast(size_t) f * channels;
            immutable float inL = interleaved[base];
            immutable float inR = channels > 1 ? interleaved[base + 1] : inL;
            immutable float input = (inL + inR) * 0.08f; // prevent comb overload on multi-source sums

            float outL = 0.0f;
            float outR = 0.0f;
            foreach (i; 0 .. NUM_COMBS) {
                outL += combL[i].process(input, room, damp1, damp2);
                outR += combR[i].process(input, room, damp1, damp2);
            }
            foreach (i; 0 .. NUM_ALLPASS) {
                outL = apL[i].process(outL);
                outR = apR[i].process(outR);
            }

            immutable float finalL = outL * wet1 + outR * wet2;
            immutable float finalR = outR * wet1 + outL * wet2;
            if (channels == 1) {
                interleaved[base] = (finalL + finalR) * 0.5f;
            } else {
                interleaved[base] = finalL;
                interleaved[base + 1] = finalR;
            }
        }
    }
}

static assert(isPod!StereoReverb);

/// Master peak limiter + soft ceiling (`tanh`) replacing harsh `[-1, 1]` hard clipping.
struct MasterLimiter {
    bool enabled = true;
    float threshold = 0.84f;     ///< ~ -1.5 dBFS knee where gain reduction begins.
    float envelope = 0.0f;
    float attackCoeff = 0.0f;
    float releaseCoeff = 0.0f;
    int configuredRate = 0;

    void configure(int sampleRate) nothrow @nogc {
        immutable float sr = sampleRate > 1000 ? cast(float) sampleRate : 48_000.0f;
        attackCoeff = expf(-1.0f / (sr * 0.0005f));   // 0.5 ms fast attack
        releaseCoeff = expf(-1.0f / (sr * 0.085f));   // 85 ms smooth release
        configuredRate = sampleRate;
    }

    void process(scope float[] interleaved, uint frames, uint channels, int sampleRate = 48_000) nothrow @nogc {
        if (channels == 0 || frames == 0)
            return;
        immutable size_t count = cast(size_t) frames * channels;
        if (interleaved.length < count)
            return;

        if (!enabled) {
            foreach (i; 0 .. count) {
                float s = interleaved[i];
                if (s > 1.0f) s = 1.0f;
                else if (s < -1.0f) s = -1.0f;
                interleaved[i] = s;
            }
            return;
        }

        if (configuredRate != sampleRate)
            configure(sampleRate);

        immutable float thr = threshold > 0.1f ? threshold : 0.1f;
        immutable float atk = attackCoeff;
        immutable float rel = releaseCoeff;
        float env = envelope;

        foreach (f; 0 .. frames) {
            immutable size_t base = cast(size_t) f * channels;
            float peak = 0.0f;
            foreach (c; 0 .. channels) {
                immutable float s = interleaved[base + c];
                immutable float a = s < 0.0f ? -s : s;
                if (a > peak) peak = a;
            }

            if (peak > env)
                env = atk * env + (1.0f - atk) * peak;
            else
                env = rel * env + (1.0f - rel) * peak;

            immutable float gain = env > thr ? (thr / env) : 1.0f;
            foreach (c; 0 .. channels) {
                immutable float y = interleaved[base + c] * gain;
                // Safety soft ceiling strictly within [-1, 1] for instantaneous transients.
                interleaved[base + c] = y > thr || y < -thr
                    ? tanhf(y * 1.05f) * 0.99f
                    : y;
            }
        }
        envelope = env;
    }
}

static assert(isPod!MasterLimiter);

private float clamp01(float v) pure nothrow @nogc {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

@("fx: limiter is transparent below threshold and prevents hard clipping above it")
@safe nothrow @nogc unittest {
    MasterLimiter lim;
    lim.configure(48_000);

    float[64] quiet = 0.4f;
    lim.process(quiet[], 32, 2, 48_000);
    assert(quiet[0] == 0.4f && quiet[63] == 0.4f);

    float[256] loud;
    foreach (i; 0 .. loud.length)
        loud[i] = (i & 2) ? 2.5f : -2.5f;
    lim.process(loud[], 128, 2, 48_000);
    foreach (s; loud)
        assert(s >= -1.0f && s <= 1.0f);
    assert(lim.envelope > 1.5f);
}

@("fx: stereo reverb produces a decaying tail when enabled and stays silent when off")
@safe unittest {
    auto rev = new StereoReverb;
    rev.setParams(ReverbParams.urbanCanyon());
    assert(rev.params.enabled);

    float[1024] buf = 0.0f;
    buf[0] = 1.0f;
    buf[1] = 1.0f;
    rev.process(buf[], 512, 2);

    float tail = 0.0f;
    foreach (_; 0 .. 4) {
        buf[] = 0.0f;
        buf[0] = 0.5f;
        buf[1] = 0.5f;
        rev.process(buf[], 512, 2);
        foreach (s; buf)
            tail += s < 0.0f ? -s : s;
    }
    assert(tail > 0.01f);

    rev.setParams(ReverbParams.off());
    buf[] = 0.0f;
    buf[0] = 1.0f;
    rev.process(buf[], 512, 2);
    assert(buf[0] == 1.0f);
}
