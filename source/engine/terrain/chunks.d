/// Terrain chunk grid: per-chunk bounds, distance-based LOD selection with
/// hysteresis, frustum culling, and the shared grid template mesh.
///
/// The template has no vertex buffer: vertex `i < G` (G = (C+1)²) is grid
/// point (i % (C+1), i / (C+1)) of a chunk; vertex `G + i` is the same point
/// pushed down by the skirt depth. One 16-bit index buffer holds every LOD
/// (step 1, 2, 4, …) followed by its skirt ring, so a frame needs one
/// instanced draw per LOD. Cells use the Box3D diagonal (x0,z1)–(x1,z0).
module engine.terrain.chunks;

import engine.core.pod : isPod, Pod;
import engine.math.bounds : Aabb;
import engine.math.frustum : Frustum;
import engine.math.vec : Vec3;
import engine.terrain.heightmap : Heightmap;
import engine.terrain.splat : MAX_TERRAIN_LAYERS, SplatMap;

@safe:

enum MAX_TERRAIN_LODS = 5;

/// One instanced-draw instance (16 bytes): chunk origin in samples + LOD + per-chunk LOD0 distance (0 = global).
struct TerrainChunkInstance {
    float sampleX = 0, sampleZ = 0;
    float lod = 0;
    float lod0Distance = 0;
}

static assert(isPod!TerrainChunkInstance && TerrainChunkInstance.sizeof == 16);

/// Index range of one LOD inside the template index buffer.
struct LodRange {
    uint first, count;
}

/// Build the template index buffer for `chunkCells` and `lodCount` LODs.
ushort[] buildGridTemplate(uint chunkCells, uint lodCount, out LodRange[MAX_TERRAIN_LODS] ranges) {
    immutable uint V = chunkCells + 1;
    immutable uint G = V * V;
    assert(2 * G <= ushort.max + 1, "chunkCells too large for 16-bit indices");
    ushort[] idx;
    foreach (lod; 0 .. lodCount) {
        immutable uint s = 1u << lod;
        assert(s <= chunkCells);
        ranges[lod].first = cast(uint) idx.length;
        ushort at(uint x, uint z) { return cast(ushort)(z * V + x); }
        for (uint z = 0; z < chunkCells; z += s)
            for (uint x = 0; x < chunkCells; x += s) {
                immutable a = at(x, z), b = at(x + s, z), c = at(x, z + s), d = at(x + s, z + s);
                idx ~= [a, c, b, c, d, b];
            }
        // Skirts along the 4 borders, both windings (cheap, no culling issues).
        void skirt(ushort p, ushort q) {
            immutable ushort ps = cast(ushort)(p + G), qs = cast(ushort)(q + G);
            idx ~= [p, ps, q, q, ps, qs, p, q, ps, q, qs, ps];
        }
        for (uint t = 0; t < chunkCells; t += s) {
            skirt(at(t, 0), at(t + s, 0));
            skirt(at(t, chunkCells), at(t + s, chunkCells));
            skirt(at(0, t), at(0, t + s));
            skirt(at(chunkCells, t), at(chunkCells, t + s));
        }
        ranges[lod].count = cast(uint) idx.length - ranges[lod].first;
    }
    return idx;
}

struct TerrainLodSettings {
    uint lodCount = MAX_TERRAIN_LODS;
    /// LOD0 is used up to this distance (meters); LOD i up to `lod0Distance * 2^i`.
    float lod0Distance = 160.0f;
    /// Fraction of each LOD band over which vertices geomorph to the next LOD.
    float morphFraction = 0.3f;
    /// Relative distance margin before a chunk switches back to a finer LOD.
    float hysteresis = 0.08f;
    /// Coarsest LOD index used for shadow casters is at least this.
    uint shadowMinLod = 1;
    /// Chunks farther than this are not drawn (0 = no limit).
    float maxDistance = 0;
}

/// Per-chunk state and the per-frame visible lists.
struct TerrainChunks {
    uint chunksX, chunksZ, chunkCells;
    float cellSize = 1;
    Vec3 origin;
    TerrainLodSettings lod;
    Pod!Aabb[] bounds;
    Pod!ubyte[] lodOf;
    /// Optional per-chunk minimum `lod0Distance` (meters); `0` uses `lod.lod0Distance`.
    Pod!float[] chunkMinLod0;
    /// Visible instances grouped by LOD (`lodFirst[l] .. + lodCount[l]`).
    Pod!TerrainChunkInstance[] visible;
    uint[MAX_TERRAIN_LODS] lodFirst, lodCount;
    uint visibleCount;
    /// Scratch for shadow views.
    Pod!TerrainChunkInstance[] scratch;

    static TerrainChunks create(ref const Heightmap h, TerrainLodSettings lod = TerrainLodSettings.init) {
        TerrainChunks c;
        immutable C = h.desc.chunkCells;
        assert((h.desc.samplesX - 1) % C == 0 && (h.desc.samplesZ - 1) % C == 0,
               "terrain samples must be chunks * chunkCells + 1");
        c.chunkCells = C;
        c.chunksX = (h.desc.samplesX - 1) / C;
        c.chunksZ = (h.desc.samplesZ - 1) / C;
        c.cellSize = h.desc.cellSize;
        c.origin = h.desc.origin;
        if (lod.lodCount > MAX_TERRAIN_LODS) lod.lodCount = MAX_TERRAIN_LODS;
        while (lod.lodCount > 1 && (1u << (lod.lodCount - 1)) > C) lod.lodCount--;
        c.lod = lod;
        immutable n = c.chunksX * c.chunksZ;
        c.bounds = new Aabb[n];
        c.lodOf = new ubyte[n];
        c.chunkMinLod0 = new float[n];
        c.chunkMinLod0[] = 0.0f;
        c.visible = new TerrainChunkInstance[n];
        c.scratch = new TerrainChunkInstance[n];
        foreach (cz; 0 .. c.chunksZ)
            foreach (cx; 0 .. c.chunksX) {
                float lo, hi;
                h.rangeMinMax(cx * C, cz * C, (cx + 1) * C, (cz + 1) * C, lo, hi);
                Aabb b;
                b.min = Vec3(c.origin.x + cx * C * c.cellSize, lo, c.origin.z + cz * C * c.cellSize);
                b.max = Vec3(b.min.x + C * c.cellSize, hi, b.min.z + C * c.cellSize);
                c.bounds[cz * c.chunksX + cx] = b;
            }
        return c;
    }

    uint chunkCount() const pure nothrow @nogc { return chunksX * chunksZ; }

    /// Effective LOD0 distance for chunk `i`, honoring per-chunk overrides.
    float effectiveLod0(size_t i) const pure nothrow @nogc {
        immutable float globalDist = lod.lod0Distance;
        if (i >= chunkMinLod0.length) return globalDist;
        return chunkMinLod0[i] > globalDist ? chunkMinLod0[i] : globalDist;
    }

    /// Ensure chunk `(cx, cz)` keeps LOD0 out to at least `minDist` meters regardless of `lod.lod0Distance`.
    void setChunkMinLod0Distance(uint cx, uint cz, float minDist) pure nothrow @nogc {
        if (cx >= chunksX || cz >= chunksZ) return;
        immutable size_t i = cast(size_t) cz * chunksX + cx;
        if (i < chunkMinLod0.length && minDist > chunkMinLod0[i])
            chunkMinLod0[i] = minDist;
    }

    /// Raise `chunkMinLod0` to at least `minLod0Distance` for every chunk whose splat footprint
    /// (with a 1-texel border margin) contains layers in `layerMask` summing to at least `threshold`.
    /// Prevents coarse LOD geomorphing from pulling embankments over flat roadbeds on low presets.
    /// Returns the number of protected chunks.
    uint preserveSplatLayers(ref const SplatMap splat, uint layerMask, float minLod0Distance,
                             ubyte threshold = 32) pure nothrow @nogc {
        if (layerMask == 0 || minLod0Distance <= 0.0f || splat.width == 0 || splat.height == 0
                || chunksX == 0 || chunksZ == 0 || chunkMinLod0.length != chunkCount())
            return 0;
        uint count = 0;
        immutable int maxTx = cast(int) splat.width - 1;
        immutable int maxTz = cast(int) splat.height - 1;
        foreach (cz; 0 .. chunksZ) {
            immutable int z0 = max(0, cast(int)(cast(ulong) cz * splat.height / chunksZ) - 1);
            immutable int z1 = min(maxTz, cast(int)(cast(ulong)(cz + 1) * splat.height / chunksZ));
            foreach (cx; 0 .. chunksX) {
                immutable int x0 = max(0, cast(int)(cast(ulong) cx * splat.width / chunksX) - 1);
                immutable int x1 = min(maxTx, cast(int)(cast(ulong)(cx + 1) * splat.width / chunksX));
                bool hit = false;
                for (int tz = z0; tz <= z1 && !hit; tz++) {
                    for (int tx = x0; tx <= x1; tx++) {
                        auto w = splat.texel(cast(uint) tx, cast(uint) tz);
                        uint sum = 0;
                        foreach (l; 0 .. MAX_TERRAIN_LAYERS)
                            if ((layerMask & (1u << l)) != 0)
                                sum += w[l];
                        if (sum >= threshold) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) {
                    setChunkMinLod0Distance(cx, cz, minLod0Distance);
                    count++;
                }
            }
        }
        return count;
    }

    private static int max(int a, int b) pure nothrow @nogc { return a > b ? a : b; }
    private static int min(int a, int b) pure nothrow @nogc { return a < b ? a : b; }

    /// Upper distance of LOD `l`'s band for a given LOD0 base distance.
    static float lodDistanceFor(float lod0Dist, uint l) pure nothrow @nogc { return lod0Dist * (1u << l); }

    /// Upper distance of LOD `l`'s band.
    float lodDistance(uint l) const pure nothrow @nogc { return lod.lod0Distance * (1u << l); }

    /// LOD for a chunk at `dist` given its previous LOD (hysteresis) and explicit LOD0 distance.
    uint selectLod(float dist, uint prev, float lod0Dist) const pure nothrow @nogc {
        uint l = 0;
        while (l + 1 < lod.lodCount && dist > lodDistanceFor(lod0Dist, l)) l++;
        // Only refine when clearly inside the finer band.
        if (l < prev && dist > lodDistanceFor(lod0Dist, l) * (1.0f - lod.hysteresis)) l = prev;
        return l;
    }

    /// LOD for a chunk at `dist` given its previous LOD (hysteresis).
    uint selectLod(float dist, uint prev) const pure nothrow @nogc {
        return selectLod(dist, prev, lod.lod0Distance);
    }

    /// Cull against the camera frustum, update LODs, and fill `visible`
    /// grouped by LOD. Returns the number of visible chunks.
    uint update(ref const Frustum view, Vec3 cameraPos) pure nothrow @nogc {
        uint[MAX_TERRAIN_LODS] counts;
        immutable n = chunkCount();
        foreach (i; 0 .. n) {
            immutable b = bounds[i];
            immutable d = distanceToAabb(b, cameraPos);
            immutable l = selectLod(d, lodOf[i], effectiveLod0(i));
            lodOf[i] = cast(ubyte) l;
        }
        // Pass 1: count visible per LOD; pass 2: scatter.
        foreach (i; 0 .. n) if (isVisible(i, view, cameraPos)) counts[lodOf[i]]++;
        uint acc = 0;
        foreach (l; 0 .. MAX_TERRAIN_LODS) { lodFirst[l] = acc; lodCount[l] = 0; acc += counts[l]; }
        foreach (i; 0 .. n) {
            if (!isVisible(i, view, cameraPos)) continue;
            immutable l = lodOf[i];
            visible[lodFirst[l] + lodCount[l]++] = instanceFor(i, l);
        }
        visibleCount = acc;
        return acc;
    }

    /// Fill `out_` with the chunks inside `view`, grouped by LOD (at least
    /// `lod.shadowMinLod`), for one shadow view. Returns the count.
    uint gatherShadow(ref const Frustum view, scope Pod!TerrainChunkInstance[] out_,
                      ref uint[MAX_TERRAIN_LODS] first, ref uint[MAX_TERRAIN_LODS] count) const pure nothrow @nogc {
        uint[MAX_TERRAIN_LODS] cnt;
        immutable n = chunkCount();
        immutable minL = lod.shadowMinLod < lod.lodCount ? lod.shadowMinLod : lod.lodCount - 1;
        foreach (i; 0 .. n) {
            if (!view.intersectsAabb(bounds[i])) continue;
            immutable l = lodOf[i] > minL ? lodOf[i] : minL;
            cnt[l]++;
        }
        uint acc = 0;
        foreach (l; 0 .. MAX_TERRAIN_LODS) { first[l] = acc; count[l] = 0; acc += cnt[l]; }
        if (acc > out_.length) return 0;
        foreach (i; 0 .. n) {
            if (!view.intersectsAabb(bounds[i])) continue;
            immutable l = lodOf[i] > minL ? lodOf[i] : minL;
            out_[first[l] + count[l]++] = instanceFor(i, l);
        }
        return acc;
    }

    private bool isVisible(size_t i, ref const Frustum view, Vec3 cameraPos) const pure nothrow @nogc {
        if (lod.maxDistance > 0 && distanceToAabb(bounds[i], cameraPos) > lod.maxDistance) return false;
        return view.intersectsAabb(bounds[i]);
    }

    private TerrainChunkInstance instanceFor(size_t i, uint l) const pure nothrow @nogc {
        immutable cx = cast(uint)(i % chunksX), cz = cast(uint)(i / chunksX);
        return TerrainChunkInstance(cast(float)(cx * chunkCells), cast(float)(cz * chunkCells),
                                    cast(float) l, effectiveLod0(i));
    }
}

float distanceToAabb(Aabb b, Vec3 p) pure nothrow @nogc {
    import std.math : sqrt;
    immutable dx = p.x < b.min.x ? b.min.x - p.x : (p.x > b.max.x ? p.x - b.max.x : 0);
    immutable dy = p.y < b.min.y ? b.min.y - p.y : (p.y > b.max.y ? p.y - b.max.y : 0);
    immutable dz = p.z < b.min.z ? b.min.z - p.z : (p.z > b.max.z ? p.z - b.max.z : 0);
    return sqrt(dx * dx + dy * dy + dz * dz);
}

unittest {
    LodRange[MAX_TERRAIN_LODS] r;
    auto idx = buildGridTemplate(8, 4, r);
    assert(r[0].first == 0);
    // LOD0: 64 cells * 6 + 4 borders * 8 segments * 12.
    assert(r[0].count == 64 * 6 + 4 * 8 * 12);
    assert(r[3].count == 1 * 6 + 4 * 1 * 12);
    assert(r[3].first + r[3].count == idx.length);
    foreach (i; idx) assert(i < 2 * 81);
}

unittest {
    import engine.terrain.heightmap : TerrainDesc;
    TerrainDesc d;
    d.samplesX = 4 * 16 + 1;
    d.samplesZ = 4 * 16 + 1;
    d.chunkCells = 16;
    d.cellSize = 10;
    auto h = Heightmap.create(d);
    TerrainLodSettings ls;
    ls.lod0Distance = 50;
    auto c = TerrainChunks.create(h, ls);
    assert(c.chunkCount() == 16 && c.lod.lodCount == MAX_TERRAIN_LODS);
    assert(c.selectLod(10, 0) == 0);
    assert(c.selectLod(120, 0) == 2);
    // Hysteresis: at 98 m (just below the LOD1 bound of 100) stay at LOD2.
    assert(c.selectLod(98, 2) == 2);
    assert(c.selectLod(80, 2) == 1);

    import engine.math.mat : Mat4;
    auto vp = Mat4.ortho(-1000, 1000, -1000, 1000, -1000, 1000);
    auto f = Frustum.fromViewProj(vp);
    immutable vis = c.update(f, Vec3(5, -45, 5)); // heights are at minHeight (-50)
    assert(vis == 16 && c.lodCount[0] >= 1);
    uint total = 0;
    foreach (l; 0 .. MAX_TERRAIN_LODS) total += c.lodCount[l];
    assert(total == 16);
    foreach (l; 0 .. MAX_TERRAIN_LODS)
        foreach (inst; c.visible[c.lodFirst[l] .. c.lodFirst[l] + c.lodCount[l]])
            assert(cast(uint) inst.lod == l);
}

@("terrain.chunks.preserveSplatLayers") unittest {
    import engine.math.mat : Mat4;
    import engine.terrain.heightmap : TerrainDesc;
    TerrainDesc d;
    d.samplesX = 4 * 16 + 1;
    d.samplesZ = 4 * 16 + 1;
    d.chunkCells = 16;
    d.cellSize = 10;
    auto h = Heightmap.create(d);
    TerrainLodSettings ls;
    ls.lod0Distance = 56.0f; // simulates low preset (0.35 * 160 m)
    auto c = TerrainChunks.create(h, ls);

    // Paint layer 0 only inside chunk (3, 3) corner (far from camera at origin).
    auto splat = SplatMap.create(16, 16);
    splat.texel(14, 14)[0] = 255;
    immutable protectedCount = c.preserveSplatLayers(splat, 1u << 0, 1000.0f);
    assert(protectedCount >= 1);
    assert(c.effectiveLod0(3 * 4 + 3) == 1000.0f);
    assert(c.effectiveLod0(0) == 56.0f);

    // Explicit per-chunk floor also works.
    c.setChunkMinLod0Distance(2, 0, 800.0f);
    assert(c.effectiveLod0(2) == 800.0f);

    auto f = Frustum.fromViewProj(Mat4.ortho(-2000, 2000, -2000, 2000, -2000, 2000));
    c.update(f, Vec3(0, 0, 0));
    // Protected chunk (3,3) stays at LOD0 despite being > 56 m away.
    assert(c.lodOf[3 * 4 + 3] == 0);
    // Unprotected chunk (0,3) drops below LOD0.
    assert(c.lodOf[3 * 4 + 0] > 0);
    // Instance carries the effective LOD0 distance for vertex geomorphing.
    bool sawProtected = false;
    foreach (inst; c.visible[c.lodFirst[0] .. c.lodFirst[0] + c.lodCount[0]])
        if (inst.sampleX == 48.0f && inst.sampleZ == 48.0f) {
            assert(inst.lod0Distance == 1000.0f);
            sawProtected = true;
        }
    assert(sawProtected);
}
