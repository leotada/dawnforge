/// Engine procedural sky: continuous day / dusk / night gradient, Mie sun
/// scatter, drifting clouds driven by `cloudCoverage`, stars, moon disc and
/// HDR sun disc. Self-contained (no bindings): used by the visible sky
/// (`sky.wgsl`) and by the runtime IBL compute pass (`ibl_sky_cs.wgsl`).

struct SkyInputs {
    /// Surface → sun (normalized).
    sunDir: vec3<f32>,
    /// Sun radiance color (0 when the directional light is off).
    sunColor: vec3<f32>,
    /// Surface → moon (normalized).
    moonDir: vec3<f32>,
    moonIntensity: f32,
    starIntensity: f32,
    cloudCoverage: f32,
    time: f32,
    /// Final multiplier (HDR exposure of the sky).
    exposure: f32,
    /// Angular size of one output pixel in radians: stars never get smaller
    /// than it, so they do not flicker when the camera moves.
    pixelAngle: f32,
    /// Optional linear-HDR gradient override (`gradientBlend` in [0, 1]).
    zenithOverride: vec3<f32>,
    midOverride: vec3<f32>,
    horizonOverride: vec3<f32>,
    gradientBlend: f32,
    /// View `d.y` where the horizon-to-mid blend finishes (`<= 0` uses 0.36).
    midHeight: f32,
};

/// Integer lattice hash in [0, 1); avoids float `fract()` seams across cell edges.
fn skyHash21i(cell: vec2<i32>) -> f32 {
    var h = bitcast<u32>(cell.x) * 0x27d4eb2du ^ bitcast<u32>(cell.y) * 0x165667b1u;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn skyHash31(p: vec3<f32>) -> f32 {
    var p3 = fract(p * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

/// Star brightness in [0, 1] along `d` (normalized): round dots with a jittered
/// center and a radial falloff. The sphere is split into equiangular cube-face
/// cells, one star per cell at most; the disc stays inside its cell, so a
/// single cell is enough and no star is clipped.
fn skyStars(d: vec3<f32>, pixelAngle: f32) -> f32 {
    const CELLS: f32 = 110.0;
    const DENSITY: f32 = 0.045;
    const QUARTER_PI: f32 = 0.78539816;
    let a = abs(d);
    var face = 0.0;
    var uvw = vec3<f32>(d.z, d.y, d.x);
    if (a.y >= a.x && a.y >= a.z) {
        face = 2.0;
        uvw = vec3<f32>(d.x, d.z, d.y);
    } else if (a.z > a.x) {
        face = 4.0;
        uvw = vec3<f32>(d.x, d.y, d.z);
    }
    face += select(0.0, 1.0, uvw.z < 0.0);
    let grid = (atan(uvw.xy / abs(uvw.z)) / QUARTER_PI * 0.5 + 0.5) * CELLS;
    let cell = vec3<f32>(min(floor(grid), vec2<f32>(CELLS - 1.0)), face * 157.0);
    if (skyHash31(cell) >= DENSITY) {
        return 0.0;
    }
    let jitter = vec2<f32>(skyHash31(cell + vec3<f32>(3.0, 17.0, 29.0)),
                           skyHash31(cell + vec3<f32>(41.0, 5.0, 11.0)));
    let center = cell.xy + 0.25 + 0.5 * jitter;
    let tanUv = tan((center / CELLS * 2.0 - 1.0) * QUARTER_PI);
    let starDir = normalize(vec3<f32>(tanUv, 1.0));
    let dist = distance(normalize(vec3<f32>(uvw.xy, abs(uvw.z))), starDir);

    // Bright stars are slightly larger; widened stars keep their energy.
    let mag = skyHash31(cell + vec3<f32>(7.0));
    let base = mix(0.0008, 0.0014, mag * mag);
    let radius = clamp(base, pixelAngle, 0.0024);
    let t = saturate(1.0 - dist / (radius * 1.5));
    return t * t * (3.0 - 2.0 * t) * (0.25 + 0.75 * mag * mag) * (base * base) / (radius * radius);
}

fn skyNoise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let ci = vec2<i32>(i);
    return mix(mix(skyHash21i(ci), skyHash21i(ci + vec2<i32>(1, 0)), u.x),
               mix(skyHash21i(ci + vec2<i32>(0, 1)), skyHash21i(ci + vec2<i32>(1, 1)), u.x), u.y);
}

fn skyFbm2(pInit: vec2<f32>) -> f32 {
    var p = pInit;
    var sum = 0.0;
    var amp = 0.5;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 5; i++) {
        sum += amp * skyNoise2(p);
        p = rot * p * 2.03 + vec2<f32>(17.3, 9.7);
        amp *= 0.5;
    }
    return sum;
}

/// Curved-earth cloud shell projection: gives natural horizon foreshortening
/// without shooting UVs to infinity at low elevation angles.
fn skyCloudProj(d: vec3<f32>, cloudH: f32) -> vec2<f32> {
    let earthR = 16.0;
    let sinE = max(d.y, 0.0);
    let shellDist = sqrt(earthR * earthR * sinE * sinE + 2.0 * earthR * cloudH + cloudH * cloudH) - earthR * sinE;
    return d.xz * shellDist;
}

/// 4-octave FBM normalized roughly to [0, 1] for billowing cumulus islands.
fn skyCloudFbm4(pInit: vec2<f32>) -> f32 {
    var p = pInit;
    var sum = 0.0;
    var amp = 0.54;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 4; i++) {
        sum += amp * skyNoise2(p);
        p = rot * p * 2.07 + vec2<f32>(17.3, 9.7);
        amp *= 0.48;
    }
    return sum;
}

/// Lightweight 2-octave FBM for stretched high-altitude cirrus wisps.
fn skyCirrusFbm(pInit: vec2<f32>) -> f32 {
    var p = pInit;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    let n0 = skyNoise2(p);
    p = rot * p * 2.15 + vec2<f32>(11.2, 5.4);
    let n1 = skyNoise2(p);
    return n0 * 0.65 + n1 * 0.35;
}

/// Cumulus / stratocumulus shape at projected cloud-plane coordinate `uv`.
/// Returns vec2(density, thickness) in [0, 1]; `thickness` preserves internal
/// relief even at high overcast/storm coverage.
fn skyCloudShape(uv: vec2<f32>, coverage: f32, time: f32) -> vec2<f32> {
    let drift1 = vec2<f32>(time * 0.012, time * 0.005);
    let drift2 = vec2<f32>(time * 0.008, -time * 0.004);
    let base = skyCloudFbm4(uv * 1.35 + drift1);
    let macroShape = clamp((base - 0.31) / 0.35, 0.0, 1.0);
    let detail = skyCloudFbm4(uv * 3.40 - drift2);
    let erode = mix(0.30, 0.16, coverage);
    let shape = macroShape - (1.0 - detail) * erode;
    let thresh = mix(0.74, 0.06, pow(coverage, 1.15));
    let soft = mix(0.08, 0.24, coverage);
    let density = smoothstep(thresh, thresh + soft, shape);
    let thickness = clamp((shape - thresh) / max(1.0 - thresh, 0.18), 0.0, 1.0);
    return vec2<f32>(density, thickness);
}

/// Cloud density in [0, 1] along `d` (0 below the horizon or when coverage is 0).
fn skyCloudDensity(d: vec3<f32>, coverage: f32, time: f32) -> f32 {
    if (d.y <= 0.005 || coverage <= 0.005) {
        return 0.0;
    }
    let uv = skyCloudProj(d, 1.0);
    let horizonFade = smoothstep(0.015, 0.11, d.y);
    return skyCloudShape(uv, coverage, time).x * horizonFade;
}

/// Sky radiance without the sun corona/disc (unexposed), plus the cloud
/// clearance the sun term needs. Split from `evalSky` so reflective surfaces
/// can evaluate the expensive part once and the direction-sensitive sun disc
/// along several directions.
struct SkyBase {
    color: vec3<f32>,
    clear: f32,   // 1 - cloud density
    cov: f32,     // cloud coverage
};

fn evalSkyBase(dirIn: vec3<f32>, s: SkyInputs) -> SkyBase {
    let d = normalize(dirIn);
    let sunDir = normalize(s.sunDir);
    let e = sunDir.y;
    let up = clamp(d.y, 0.0, 1.0);
    let horizBand = exp(-abs(d.y) * 5.2);

    // Gradient keyframes: night → dusk → day, by sun elevation.
    let nightZ = vec3<f32>(0.004, 0.007, 0.018);
    let nightH = vec3<f32>(0.018, 0.026, 0.050);
    let duskZ = vec3<f32>(0.11, 0.19, 0.42);
    let duskH = vec3<f32>(0.98, 0.55, 0.30);
    let dayZ = vec3<f32>(0.10, 0.29, 0.74);
    let dayM = vec3<f32>(0.34, 0.58, 0.90);
    let dayH = vec3<f32>(0.74, 0.86, 0.97);
    let tDusk = smoothstep(-0.20, -0.02, e);
    let tDay = smoothstep(0.02, 0.30, e);
    let zen = mix(mix(nightZ, duskZ, tDusk), dayZ, tDay);
    let hor = mix(mix(nightH, duskH, tDusk), dayH, tDay);
    let mid = mix(mix(nightZ, duskZ, tDusk), dayM, tDay);

    let gBlend = clamp(s.gradientBlend, 0.0, 1.0);
    let zenC = mix(zen, s.zenithOverride, gBlend);
    let midC = mix(mid, s.midOverride, gBlend);
    let horC = mix(hor, s.horizonOverride, gBlend);
    let midTop = select(0.36, clamp(s.midHeight, 0.05, 0.90), s.midHeight > 0.0 && gBlend > 0.0);

    var sky: vec3<f32>;
    if (d.y >= 0.0) {
        sky = mix(horC, midC, smoothstep(0.0, midTop, up));
        sky = mix(sky, zenC, smoothstep(0.24, 0.92, up));
    } else {
        let ground = horC * 0.18;
        sky = mix(horC, ground, smoothstep(0.0, 0.30, -d.y));
    }

    // Overcast skies flatten toward grey; keep blue vivid in fair weather and sunshowers.
    let cov = clamp(s.cloudCoverage, 0.0, 1.0);
    let lum = dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722));
    sky = mix(sky, vec3<f32>(lum) * 0.85, smoothstep(0.35, 0.95, cov) * 0.68);

    // Mie scatter toward the sun azimuth (strongest at dusk).
    let sunCos = max(dot(d, sunDir), 0.0);
    let scatter = pow(sunCos, 6.0) * (0.28 + 0.72 * horizBand);
    sky += s.sunColor * scatter * mix(0.22, 0.65, tDusk * (1.0 - tDay)) * (1.0 - cov * 0.7);

    // Two-layer procedural clouds (high cirrus + directionally lit cumulus/stratocumulus).
    var clouds = 0.0;
    var cirrus = 0.0;
    var cMain = vec2<f32>(0.0, 0.0);
    var cloudUv = vec2<f32>(0.0, 0.0);
    if (d.y > 0.005 && cov > 0.005) {
        cloudUv = skyCloudProj(d, 1.0);
        cMain = skyCloudShape(cloudUv, cov, s.time);
        clouds = cMain.x * smoothstep(0.015, 0.11, d.y);

        let cirrusMask = (1.0 - smoothstep(0.50, 0.78, cov)) * smoothstep(0.06, 0.18, cov) * smoothstep(0.02, 0.14, d.y);
        if (cirrusMask > 0.001) {
            let cirrusUv = skyCloudProj(d, 1.8) * vec2<f32>(1.05, 2.60) + vec2<f32>(s.time * 0.008, -s.time * 0.004);
            let cn = skyCirrusFbm(cirrusUv);
            cirrus = smoothstep(0.56, 0.82, cn) * cirrusMask * 0.18;
        }
    }
    let totalOcc = clamp(clouds + cirrus * 0.45, 0.0, 1.0);
    let clearSky = 1.0 - totalOcc;
    if (s.starIntensity > 0.0 && d.y > 0.0) {
        let star = skyStars(d, s.pixelAngle);
        sky += vec3<f32>(0.9, 0.95, 1.0) * star * s.starIntensity * clearSky * smoothstep(0.0, 0.15, d.y);
    }
    let moonDirN = normalize(s.moonDir);
    let moonCos = max(dot(d, moonDirN), 0.0);
    if (s.moonIntensity > 0.0) {
        let disc = smoothstep(0.99950, 0.99975, moonCos);
        let glow = pow(moonCos, 200.0) * 0.15;
        sky += vec3<f32>(0.85, 0.9, 1.0) * (disc * 2.5 + glow) * s.moonIntensity * mix(1.0, 0.20, totalOcc);
    }

    // Soft high-altitude cirrus streaks behind the cumulus deck.
    if (cirrus > 0.001) {
        var cirrusCol = mix(vec3<f32>(0.88, 0.92, 0.98), s.sunColor * 1.15 + vec3<f32>(0.22), 0.50) * mix(0.04, 1.0, tDay);
        cirrusCol = mix(cirrusCol, duskH * 0.95, tDusk * (1.0 - tDay) * 0.65);
        sky = mix(sky, cirrusCol, cirrus);
    }

    // Cumulus / stratocumulus with 1-tap directional sun shadowing and forward-scatter silver lining.
    if (clouds > 0.001) {
        let sunHoriz = normalize(vec2<f32>(sunDir.x, sunDir.z) + vec2<f32>(1e-4, 0.0));
        let cSun = skyCloudShape(cloudUv + sunHoriz * mix(0.12, 0.24, cov), cov, s.time);
        let shadowTau = max(cSun.y - 0.08, 0.0) * mix(1.35, 2.35, cov) + cMain.y * mix(0.25, 0.65, cov);
        let lightEnergy = exp(-shadowTau);
        let silver = (pow(sunCos, 8.0) * 0.55 + pow(sunCos, 32.0) * 0.75) * (1.0 - cov * 0.50) * (1.0 - cMain.y * 0.55);

        let sunLit = mix(vec3<f32>(0.96, 0.98, 1.02), s.sunColor * 1.15 + vec3<f32>(0.28), 0.70);
        let fairShade = vec3<f32>(0.50, 0.59, 0.74);
        let stormShade = vec3<f32>(0.24, 0.28, 0.34);
        let shadeCol = mix(fairShade, stormShade, smoothstep(0.35, 0.95, cov));
        let topCol = mix(sunLit, vec3<f32>(0.68, 0.72, 0.77), smoothstep(0.55, 0.98, cov) * 0.55);
        var cloudCol = (mix(shadeCol, topCol, clamp(0.18 + 0.82 * lightEnergy, 0.0, 1.0)) + s.sunColor * silver) * mix(0.035, 1.0, tDay);
        let duskAmt = tDusk * (1.0 - tDay);
        cloudCol = mix(cloudCol, mix(shadeCol * 0.45, duskH * 1.08, clamp(0.25 + 0.75 * lightEnergy, 0.0, 1.0)), duskAmt * 0.72);
        if (s.moonIntensity > 0.0) {
            cloudCol += vec3<f32>(0.45, 0.55, 0.72) * (0.04 + 0.14 * pow(moonCos, 10.0)) * s.moonIntensity * (1.0 - tDay);
        }
        sky = mix(sky, cloudCol, clouds * 0.94);
    }

    return SkyBase(sky, clearSky, cov);
}

/// Sun corona and HDR disc along `dirIn` (unexposed), hidden below the
/// horizon and behind the clouds of `base`.
fn evalSkySun(dirIn: vec3<f32>, s: SkyInputs, base: SkyBase) -> vec3<f32> {
    let d = normalize(dirIn);
    let sunCos = max(dot(d, normalize(s.sunDir)), 0.0);
    let horizonVis = smoothstep(-0.04, 0.04, d.y);
    let halo = pow(sunCos, 64.0) * 1.35 + pow(sunCos, 12.0) * 0.16;
    let disc = smoothstep(0.99935, 0.99978, sunCos) * 20.0;
    return s.sunColor * (halo * (1.0 - base.cov * 0.6) + disc * base.clear) * horizonVis;
}

fn evalSky(dirIn: vec3<f32>, s: SkyInputs) -> vec3<f32> {
    let base = evalSkyBase(dirIn, s);
    return max(base.color + evalSkySun(dirIn, s, base), vec3<f32>(0.0)) * s.exposure;
}
