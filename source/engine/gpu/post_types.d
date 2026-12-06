/// Shared POD types, enums, and settings for `engine.gpu.post`.
module engine.gpu.post_types;

import bindings.wgpu;
public import engine.gpu.auto_exposure : AutoExposureSettings;
public import engine.gpu.post_aa : AaMode;
import engine.gpu.shader : isValidUniformStruct;
import engine.math.mat : Mat4;
import engine.scene.camera : Camera;

@safe:

/// Color format for the offscreen scene / HDR post inputs.
enum WGPUTextureFormat SCENE_COLOR_FORMAT = WGPUTextureFormat.rgba16Float;

/// Insertion point for a custom fullscreen post pass.
enum PostStage : ubyte {
    /// Runs on linear HDR color (`SCENE_COLOR_FORMAT`) before bloom & tonemap.
    beforeTonemap,
    /// Runs on LDR surface color after tonemap/FXAA and before UI rendering.
    afterTonemap,
    /// Runs on LDR surface color after UI rendering (affects HUD as well).
    afterUi,
}

/// Encoding of the tone-mapped image for the display.
enum OutputTransfer : ubyte {
    /// `pow(x, 1 / 2.2)`.
    gamma22,
    /// Exact sRGB curve: an unlit sRGB texture returns its own codes.
    srgb,
}

/// Runtime toggles for the post stack. Owned by `Renderer`.
struct PostSettings {
    float exposure = 1.0f;
    bool bloom = true;
    bool fxaa = true;
    /// 0 = ACES, 1 = Reinhard, 2 = linear (clamp), 3 = AgX.
    int tonemapMode = 0;
    /// Composite bloom after tone mapping as `1 - (1 - scene)(1 - bloom)`
    /// instead of adding it to the HDR scene before tone mapping.
    bool bloomScreen = false;
    // Visible bloom with Karis/clamp keeping fireflies in check.
    float bloomThreshold = 1.2f;
    float bloomKnee = 0.7f;
    float bloomStrength = 0.12f;
    float bloomClamp = 8.0f;
    /// Number of bloom mip levels used (clamped to 3..7).
    int bloomRadius = 5;
    /// Post-tonemap color adjustments (1.0 = neutral).
    float saturation = 1.0f;
    float contrast = 1.0f;
    /// Display encoding. Use `srgb` together with sRGB color textures.
    OutputTransfer outputTransfer = OutputTransfer.gamma22;
    /// Antialiasing filter. `legacy` follows `fxaa`.
    AaMode aaMode = AaMode.legacy;
    /// `fxaaQuality`: sub-pixel smoothing (0 = edges only, 1 = softest).
    float fxaaSubpix = 0.5f;
    /// `fxaaQuality`: minimum local contrast, relative to the local maximum.
    float fxaaEdgeThreshold = 0.125f;
    /// `smaa`: luma difference that makes an edge (0.05 = ultra, 0.1 = high, 0.15 = low).
    float smaaThreshold = 0.1f;
    /// `cmaa2`: luma difference that makes an edge (0.05 = ultra, 0.07 = high, 0.15 = low).
    float cmaa2Threshold = 0.07f;
    /// Contrast adaptive sharpening after any AA mode (0 = pass skipped, 1 = strongest).
    float sharpness = 0.0f;
    /// Exposure metered from the image. `exposure` still multiplies the result.
    AutoExposureSettings autoExposure;
    /// Weight of the 3D color table (`Renderer.setColorLut`).
    float lutStrength = 1.0f;

    /// AA filter in effect.
    AaMode effectiveAa() const pure nothrow @nogc {
        return aaMode == AaMode.legacy ? (fxaa ? AaMode.fxaa : AaMode.off) : aaMode;
    }
}

/// Named targets one pass can read.
enum MAX_POST_INPUTS = 4;

/// Description of a custom fullscreen pass (`Renderer.addPostPass`).
struct PostPassDesc {
    /// Fragment shader (`fs_main`); the vertex shader and bindings are added when missing.
    const(char)[] wgsl;
    size_t uniformBytes = 64;
    PostStage stage = PostStage.afterTonemap;
    /// Bind scene depth, camera and the named inputs at `@group(1)`
    /// (`common/post_scene.wgsl` is prepended). Implied by `inputs`.
    bool sceneInputs = false;
    /// Named targets read as `input0 .. input3`. Each must be the `output` of a
    /// pass added before this one. Their content is this frame's.
    const(char)[][MAX_POST_INPUTS] inputs;
    /// Named target this pass writes instead of the color chain. Empty = chain.
    /// Passes sharing one name must agree on `scale` and `format`.
    const(char)[] output;
    /// Target size divisor (1 = full resolution, 2 = half, ...). Only with `output`.
    uint scale = 1;
    /// Target format: a filterable color format. Only with `output`.
    WGPUTextureFormat format = SCENE_COLOR_FORMAT;
}

/// GPU mirror of WGSL `SceneCamera` (`common/post_scene.wgsl`).
struct PostSceneCamera {
    float[16] view;
    float[16] proj;
    float[16] viewProj;
    float[16] invView;
    float[16] invProj;
    float[16] invViewProj;
    float[4] position = 0;
    float[4] planes = [0.1f, 100.0f, 0.0f, 0.0f];
    float[4] viewport = [0.0f, 0.0f, 1.0f, 1.0f];

    static PostSceneCamera make(ref const Camera c, float[4] viewport, float time) pure nothrow @nogc {
        PostSceneCamera s;
        immutable view = Mat4.lookAt(c.position, c.target, c.up);
        immutable proj = Mat4.perspective(c.fovY, c.aspect, c.near, c.far);
        immutable vp = proj * view;
        s.view = view.m;
        s.proj = proj.m;
        s.viewProj = vp.m;
        s.invView = view.inverse().m;
        s.invProj = proj.inverse().m;
        s.invViewProj = vp.inverse().m;
        s.position = [c.position.x, c.position.y, c.position.z, time];
        s.planes = [c.near, c.far, 1, 0];
        s.viewport = viewport;
        return s;
    }
}
static assert(PostSceneCamera.sizeof == 432);
static assert(isValidUniformStruct!PostSceneCamera);

/// Formats accepted for named targets: renderable and filterable.
package(engine.gpu) bool isPostTargetFormat(WGPUTextureFormat f) pure nothrow @nogc {
    switch (f) with (WGPUTextureFormat) {
        case r8Unorm, rg8Unorm, rgba8Unorm, r16Float, rg16Float, rgba16Float: return true;
        default: return false;
    }
}
