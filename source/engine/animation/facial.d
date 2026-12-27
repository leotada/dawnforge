/// Lightweight PS3-style skeletal facial animation (`jaw` speech + `eyelidL`/`eyelidR` blink).
///
/// Reuses the existing `skinPalettes` storage buffer with render-only joints parented to `head`:
/// zero WGSL shader edits, zero vertex-layout changes, automatic shadow deformation, and safe
/// no-op fallback for skeletons without facial joints.
module engine.animation.facial;

import std.math : exp, sin, PI;

import engine.animation.ecs.assets : SkinBinding;
import engine.animation.math.soa : SoaTransform;
import engine.animation.skeleton : findJoint, kMaxJoints, makeSkeleton, Skeleton;
import engine.core.pod : isPod;
import engine.math.mat : Mat4;
import engine.math.quat : Quat;
import engine.math.vec : Vec3;

@safe:

/// Render-only facial joint indices and model-space rotation pivots extracted from a `SkinBinding`.
struct FacialRig {
    int headJoint = -1;
    int jawJoint = -1;
    int eyelidLJoint = -1;
    int eyelidRJoint = -1;
    Vec3 jawPivot = Vec3(0, 0, 0);
    Vec3 eyelidLPivot = Vec3(0, 0, 0);
    Vec3 eyelidRPivot = Vec3(0, 0, 0);
    Vec3 pitchAxis = Vec3(1.0f, 0.0f, 0.0f);
    /// Maximum jaw pitch rotation in radians (~5.6 deg for wide shout; speech uses `speechOpenMax`).
    float maxJawAngle = 0.098f;
    /// Maximum upper-eyelid pitch rotation in radians (~38.4 deg around true eyeball center; keeps grazing Fresnel low).
    float maxBlinkAngle = 0.67f;
    /// Subtle forward (-Z) cornea clearance applied while blinking so low-poly lids never clip sclera.
    float blinkForwardOffset = 0.0034f;

    /// True when at least one facial joint is mapped.
    bool hasAny() const pure nothrow @nogc {
        return jawJoint >= 0 || eyelidLJoint >= 0 || eyelidRJoint >= 0;
    }
}
static assert(isPod!FacialRig);

/// Per-instance facial animation state (POD, `@nogc`).
struct FacialState {
    float jawOpen = 0.0f;     /// normalized mouth opening `0..1`
    float blink = 0.0f;       /// normalized eyelid closure `0..1` (`0` = open, `1` = closed)
    float blinkTimer = 0.0f;  /// seconds remaining until the next blink
    float blinkPhase = -1.0f; /// `>= 0` while blinking (`0..1` across `blinkDuration`)
    float speakPhase = 0.0f;  /// running oscillator phase while speaking
    uint seed = 0;            /// deterministic per-character blink jitter seed
    bool initialized = false;
}
static assert(isPod!FacialState);

/// Tunable parameters for procedural blinking and syllabic jaw motion.
struct FacialConfig {
    float minBlinkInterval = 2.6f;
    float maxBlinkInterval = 5.8f;
    float blinkDuration = 0.15f;
    float speechRateHz = 4.6f;
    float speechOpenMax = 0.46f;
    float jawCloseRate = 10.0f;
}
static assert(isPod!FacialConfig);

private uint mixHash(uint x) pure nothrow @nogc {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

private float hashUnit(ref uint seed) pure nothrow @nogc {
    seed = mixHash(seed + 0x9E3779B9u);
    return cast(float)(seed & 0x00FFFFFFu) / cast(float) 0x01000000u;
}

private float nextBlinkDelay(ref uint seed, const ref FacialConfig cfg) pure nothrow @nogc {
    immutable lo = cfg.minBlinkInterval > 0.1f ? cfg.minBlinkInterval : 0.1f;
    immutable hi = cfg.maxBlinkInterval > lo ? cfg.maxBlinkInterval : lo;
    return lo + (hi - lo) * hashUnit(seed);
}

private float blinkEnvelope(float p) pure nothrow @nogc {
    if (p <= 0.0f || p >= 1.0f) return 0.0f;
    // Fast close (0..0.38), brief closed hold (0.38..0.52), softer open (0.52..1.0).
    if (p < 0.38f) {
        immutable t = p / 0.38f;
        return t * t * (3.0f - 2.0f * t);
    }
    if (p <= 0.52f)
        return 1.0f;
    immutable t = (1.0f - p) / 0.48f;
    return t * t * (3.0f - 2.0f * t);
}

/// Advance per-instance blink timer and syllabic speech jaw oscillator (`@nogc`).
void stepFacial(ref FacialState st, bool speaking, float speakIntensity, float dt,
                FacialConfig cfg = FacialConfig.init) pure nothrow @nogc {
    if (dt < 0.0f) dt = 0.0f;
    if (!st.initialized) {
        st.initialized = true;
        st.blinkTimer = nextBlinkDelay(st.seed, cfg);
        st.blinkPhase = -1.0f;
        st.blink = 0.0f;
    }

    if (st.blinkPhase >= 0.0f) {
        immutable dur = cfg.blinkDuration > 0.04f ? cfg.blinkDuration : 0.04f;
        st.blinkPhase += dt / dur;
        if (st.blinkPhase >= 1.0f) {
            st.blinkPhase = -1.0f;
            st.blink = 0.0f;
            st.blinkTimer = nextBlinkDelay(st.seed, cfg);
        } else {
            st.blink = blinkEnvelope(st.blinkPhase);
        }
    } else {
        st.blinkTimer -= dt;
        if (st.blinkTimer <= 0.0f) {
            st.blinkPhase = 0.0f;
            st.blink = 0.0f;
        }
    }

    if (speaking && speakIntensity > 0.0f) {
        immutable clamped = speakIntensity > 1.0f ? 1.0f : speakIntensity;
        st.speakPhase += dt * cfg.speechRateHz * cast(float)(2.0 * PI);
        // Two incommensurate sines produce natural non-robotic syllable cadence.
        immutable wave = 0.5f + 0.5f * (0.65f * sin(st.speakPhase) + 0.35f * sin(st.speakPhase * 1.73f + 0.8f));
        immutable target = wave * cfg.speechOpenMax * clamped;
        immutable blend = 1.0f - exp(-dt * 20.0f);
        st.jawOpen += (target - st.jawOpen) * blend;
    } else if (st.jawOpen > 0.0f) {
        st.jawOpen *= exp(-dt * cfg.jawCloseRate);
        if (st.jawOpen < 1e-4f) st.jawOpen = 0.0f;
    }
    if (st.jawOpen < 0.0f) st.jawOpen = 0.0f;
    if (st.jawOpen > 1.0f) st.jawOpen = 1.0f;
}

/// Append render-only overlay joints (e.g. `["jaw", "eyelidL", "eyelidR"]`) to `base`,
/// preserving indices `0 .. base.numJoints - 1` untouched.
bool extendSkeleton(scope ref const Skeleton base, scope const(string)[] extraNames,
                    scope const(int)[] extraParents, out Skeleton extended) pure nothrow {
    if (extraNames.length != extraParents.length) return false;
    immutable baseCount = base.numJoints;
    immutable total = baseCount + cast(int) extraNames.length;
    if (total > kMaxJoints) return false;

    foreach (i, p; extraParents) {
        if (p < -1 || p >= baseCount + cast(int) i)
            return false;
    }

    auto parents = new short[total];
    foreach (i; 0 .. baseCount) parents[i] = base.parents[i];
    foreach (i, p; extraParents) parents[baseCount + i] = cast(short) p;

    auto names = new const(char)[][total];
    foreach (i; 0 .. baseCount) names[i] = base.jointName(i).idup;
    foreach (i, n; extraNames) names[baseCount + i] = n;

    immutable soaCount = (total + 3) / 4;
    auto rest = new SoaTransform[soaCount];
    foreach (i; 0 .. soaCount) {
        if (i < base.restPoses.length)
            rest[i] = base.restPoses[i];
        else
            rest[i] = SoaTransform.identity();
    }
    extended = makeSkeleton(parents, rest, names);
    return true;
}

/// Extract facial joint indices and model-space pivots (`-inverseBind.translation`) from a skin binding.
FacialRig extractFacialRig(scope ref const SkinBinding binding, scope ref const Skeleton skeleton,
                           scope const(char)[] jawName = "jaw",
                           scope const(char)[] eyelidLName = "eyelidL",
                           scope const(char)[] eyelidRName = "eyelidR",
                           scope const(char)[] headName = "head") pure nothrow @nogc {
    FacialRig rig;
    rig.headJoint = findJoint(skeleton, headName);
    rig.jawJoint = findJoint(skeleton, jawName);
    rig.eyelidLJoint = findJoint(skeleton, eyelidLName);
    rig.eyelidRJoint = findJoint(skeleton, eyelidRName);

    foreach (skinIdx, skelIdx; binding.remap) {
        if (skinIdx >= binding.inverseBinds.length) break;
        immutable col = binding.inverseBinds[skinIdx].cols[3];
        immutable pivot = Vec3(-col.x, -col.y, -col.z);
        if (cast(int) skelIdx == rig.jawJoint)
            rig.jawPivot = pivot;
        else if (cast(int) skelIdx == rig.eyelidLJoint)
            rig.eyelidLPivot = pivot;
        else if (cast(int) skelIdx == rig.eyelidRJoint)
            rig.eyelidRPivot = pivot;
    }
    // Verify each mapped facial joint is actually referenced by the glTF skin binding.
    bool hasJaw, hasL, hasR;
    foreach (skelIdx; binding.remap) {
        if (cast(int) skelIdx == rig.jawJoint) hasJaw = true;
        else if (cast(int) skelIdx == rig.eyelidLJoint) hasL = true;
        else if (cast(int) skelIdx == rig.eyelidRJoint) hasR = true;
    }
    if (!hasJaw) rig.jawJoint = -1;
    if (!hasL) rig.eyelidLJoint = -1;
    if (!hasR) rig.eyelidRJoint = -1;
    return rig;
}

private Mat4 pivotRot(Vec3 pivot, Vec3 axis, float angle) pure nothrow @nogc {
    return Mat4.translation(pivot.x, pivot.y, pivot.z)
         * Mat4.trs(Vec3(0, 0, 0), Quat.fromAxisAngle(axis, angle), Vec3(1, 1, 1))
         * Mat4.translation(-pivot.x, -pivot.y, -pivot.z);
}

/// Write facial joint matrices into `palette` relative to `headPalette`.
/// Negative pitch around `+X` lowers both the mandible (`-Z` forward) and upper eyelids in Y-up space.
void applyFacialRig(const ref FacialRig rig, const ref FacialState st,
                    Mat4 headPalette, scope Mat4[] palette) pure nothrow @nogc {
    if (rig.jawJoint >= 0 && cast(size_t) rig.jawJoint < palette.length) {
        palette[rig.jawJoint] = st.jawOpen > 1e-4f
            ? headPalette * pivotRot(rig.jawPivot, rig.pitchAxis, -st.jawOpen * rig.maxJawAngle)
            : headPalette;
    }
    if (rig.eyelidLJoint >= 0 && cast(size_t) rig.eyelidLJoint < palette.length) {
        if (st.blink > 1e-4f) {
            immutable bulge = Mat4.translation(0.0f, 0.0f, -st.blink * rig.blinkForwardOffset);
            palette[rig.eyelidLJoint] = headPalette * bulge * pivotRot(rig.eyelidLPivot, rig.pitchAxis, -st.blink * rig.maxBlinkAngle);
        } else {
            palette[rig.eyelidLJoint] = headPalette;
        }
    }
    if (rig.eyelidRJoint >= 0 && cast(size_t) rig.eyelidRJoint < palette.length) {
        if (st.blink > 1e-4f) {
            immutable bulge = Mat4.translation(0.0f, 0.0f, -st.blink * rig.blinkForwardOffset);
            palette[rig.eyelidRJoint] = headPalette * bulge * pivotRot(rig.eyelidRPivot, rig.pitchAxis, -st.blink * rig.maxBlinkAngle);
        } else {
            palette[rig.eyelidRJoint] = headPalette;
        }
    }
}

private Vec3 mulPoint(const ref Mat4 mat, Vec3 p) pure nothrow @nogc {
    return Vec3(
        mat.m[0] * p.x + mat.m[4] * p.y + mat.m[8]  * p.z + mat.m[12],
        mat.m[1] * p.x + mat.m[5] * p.y + mat.m[9]  * p.z + mat.m[13],
        mat.m[2] * p.x + mat.m[6] * p.y + mat.m[10] * p.z + mat.m[14],
    );
}

@("facial.blinkSpeechAndPivots") @safe unittest {
    import std.math : abs;
    import engine.animation.math.simd : Float4x4, SimdFloat4;

    // Extend a minimal 2-joint body skeleton with jaw + eyelids parented to head (index 1).
    auto parents = new short[2];
    parents[0] = -1; parents[1] = 0;
    auto rest = new SoaTransform[1];
    rest[0] = SoaTransform.identity();
    const(char)[][] names = ["pelvis", "head"];
    auto baseSk = makeSkeleton(parents, rest, names);

    static immutable string[3] fNames = ["jaw", "eyelidL", "eyelidR"];
    static immutable int[3] fParents = [1, 1, 1];
    Skeleton extSk;
    assert(extendSkeleton(baseSk, fNames[], fParents[], extSk));
    assert(extSk.numJoints == 5);
    assert(extSk.jointName(2) == "jaw" && extSk.parents[2] == 1);
    assert(extSk.jointName(3) == "eyelidL" && extSk.parents[3] == 1);
    assert(extSk.jointName(4) == "eyelidR" && extSk.parents[4] == 1);

    // Extract pivots from standard glTF inverseBindMatrices T(-pivot).
    SkinBinding bind;
    bind.remap = [0u, 1u, 2u, 3u, 4u];
    bind.inverseBinds = new Float4x4[5];
    foreach (i; 0 .. 5) bind.inverseBinds[i] = Float4x4.identity();
    bind.inverseBinds[2].cols[3] = SimdFloat4(0.0f, -1.66f, 0.05f, 1.0f);   // pivot (0, 1.66, -0.05)
    bind.inverseBinds[3].cols[3] = SimdFloat4(0.03f, -1.67f, 0.13f, 1.0f);  // pivot (-0.03, 1.67, -0.13)
    bind.inverseBinds[4].cols[3] = SimdFloat4(-0.03f, -1.67f, 0.13f, 1.0f); // pivot (+0.03, 1.67, -0.13)
    immutable rig = extractFacialRig(bind, extSk);
    assert(rig.hasAny());
    assert(rig.jawJoint == 2 && rig.eyelidLJoint == 3 && rig.eyelidRJoint == 4);
    assert(abs(rig.jawPivot.y - 1.66f) < 1e-5f && abs(rig.jawPivot.z + 0.05f) < 1e-5f);

    // Fallback when skin binding has only body joints (no facial joints).
    SkinBinding bodyOnly;
    bodyOnly.remap = [0u, 1u];
    bodyOnly.inverseBinds = [Float4x4.identity(), Float4x4.identity()];
    immutable noRig = extractFacialRig(bodyOnly, extSk);
    assert(!noRig.hasAny());

    // Step blink schedule and speech oscillator (no GC, deterministic).
    FacialConfig cfg;
    FacialState st;
    st.seed = 42u;
    float maxBlink = 0.0f;
    float maxJaw = 0.0f;
    bool sawBlink = false;
    foreach (step; 0 .. 650) {
        stepFacial(st, step < 120, 1.0f, 0.01f, cfg);
        if (st.blink > maxBlink) maxBlink = st.blink;
        if (st.blink > 0.99f) sawBlink = true;
        if (st.jawOpen > maxJaw) maxJaw = st.jawOpen;
    }
    assert(sawBlink && maxBlink <= 1.0f);
    assert(maxJaw > 0.25f && maxJaw <= cfg.speechOpenMax + 1e-4f);
    assert(st.jawOpen == 0.0f);

    // Pivot invariance and downward motion on both jaw and upper eyelid.
    Mat4[5] pal;
    foreach (ref m; pal) m = Mat4.identity();
    immutable headPal = Mat4.translation(1.0f, 0.0f, 2.0f);
    st.jawOpen = 1.0f;
    st.blink = 1.0f;
    applyFacialRig(rig, st, headPal, pal[]);

    immutable jawPivotAfter = mulPoint(pal[rig.jawJoint], rig.jawPivot);
    immutable jawPivotWant = mulPoint(headPal, rig.jawPivot);
    assert(abs(jawPivotAfter.y - jawPivotWant.y) < 1e-4f && abs(jawPivotAfter.z - jawPivotWant.z) < 1e-4f);

    immutable chinBefore = mulPoint(headPal, Vec3(0.0f, 1.59f, -0.14f));
    immutable chinAfter = mulPoint(pal[rig.jawJoint], Vec3(0.0f, 1.59f, -0.14f));
    assert(chinAfter.y < chinBefore.y - 0.008f);

    immutable lidBefore = mulPoint(headPal, Vec3(-0.03f, 1.678f, -0.142f));
    immutable lidAfter = mulPoint(pal[rig.eyelidLJoint], Vec3(-0.03f, 1.678f, -0.142f));
    assert(lidAfter.y < lidBefore.y - 0.008f && lidAfter.z <= lidBefore.z);

    // Unmapped rig leaves palette untouched.
    Mat4[2] shortPal = [Mat4.identity(), Mat4.identity()];
    applyFacialRig(noRig, st, headPal, shortPal[]);
    assert(shortPal[0].m[12] == 0.0f && shortPal[1].m[12] == 0.0f);
}
