/// CPU layout builder for `StaticInstanceBuffer`: groups static instances by
/// `(mesh, material)`, assigns them to XZ grid cells, and sorts them into
/// contiguous GPU instance ranges.
module engine.scene.static_layout;

import engine.core.pod : isPod;
import engine.gpu.pipeline : DecalReceiver, TexInstanceData;
import engine.graphics.types : Color4;
import engine.math.bounds : Aabb, BoundingSphere, maxAxisScale;
import engine.math.mat : Mat4;
import engine.math.vec : Vec3, Vec4;

@safe:

/// One static prop: indices into the mesh / material tables plus a transform.
struct StaticInstanceDesc {
    uint mesh;
    uint material;
    Mat4 model;
    Color4 tint = Color4.white;
    /// Same meaning as `Scene3DTextured.drawMatrix`'s `custom`.
    float[4] custom = [1.0f, 0.0f, 0.0f, 0.0f];
    /**
     * Parts of one object (a tree's trunk, leaves and flowers) share a nonzero
     * id. They are culled and pick their LOD from the bounding sphere of the
     * whole object, so they appear, vanish and change level together. Give
     * their meshes the same LOD errors (`buildObjectLod`) for equal levels.
     * 0 = an object of its own.
     */
    uint objectId;
    /// Decals that paint this instance (`Scene3DTextured.drawMatrix`'s `decals`).
    DecalReceiver decals;
}

/// One (mesh, material) group with its culling and LOD parameters.
struct StaticGroup {
    uint mesh;
    uint material;
    float minDistance = 0;
    float maxDistance = 0;
    float minPixelSize = 0;
    ubyte lodLevels;
    float lodMeshScale = 1;
    float[8] lodErrors;
}
static assert(isPod!StaticGroup);

/// Contiguous instances of one group inside one cell.
struct StaticRange {
    uint group;
    uint cell;
    uint firstInstance;
    uint count;
    /// World bounds of every instance sphere in the range.
    Aabb bounds;
    /// Largest instance axis scale (LOD world scale).
    float maxScale = 1;
    /// Largest instance world-sphere radius (min-pixel culling).
    float maxRadius = 0;
}
static assert(isPod!StaticRange);

/// CPU result of `buildStaticLayout` (load time).
struct StaticLayout {
    TexInstanceData[] instances;
    StaticGroup[] groups;
    StaticRange[] ranges;
    /// `slotOf[descIndex]` = position of that instance in `instances`.
    uint[] slotOf;
    /// `cellBounds[cell]` = union of every range bound in that cell (empty for unused cells).
    Aabb[] cellBounds;
    /// World culling sphere per instance slot (the object's sphere for `objectId` parts).
    BoundingSphere[] spheres;
    /// Per slot: the object's sphere in the instance's local space (radius 0
    /// without `objectId`), so `updateInstance` can move it. Empty when no
    /// instance has an id.
    BoundingSphere[] objectLocal;
}

/**
 * Sort `descs` by (group, cell) and build the range table.
 * `meshSpheres[i]` is the object-space bounding sphere of mesh `i`.
 * Cells are `cellSize` squares on XZ anchored at the instances' minimum corner.
 */
StaticLayout buildStaticLayout(scope const(StaticInstanceDesc)[] descs,
                               scope const(BoundingSphere)[] meshSpheres, float cellSize) {
    import std.algorithm.sorting : sort;
    import std.exception : enforce;

    StaticLayout layout;
    if (descs.length == 0) return layout;
    if (!(cellSize > 0)) cellSize = 128;

    // Groups in first-seen order.
    uint[ulong] groupOf;
    auto keyGroup = new uint[descs.length];
    auto spheres = new BoundingSphere[descs.length];
    float minX = float.infinity, minZ = float.infinity;
    foreach (i, ref d; descs) {
        enforce(d.mesh < meshSpheres.length, "StaticInstanceBuffer: mesh index out of range");
        immutable key = (cast(ulong) d.mesh << 32) | d.material;
        if (auto p = key in groupOf) {
            keyGroup[i] = *p;
        } else {
            immutable g = cast(uint) layout.groups.length;
            groupOf[key] = g;
            StaticGroup grp;
            grp.mesh = d.mesh;
            grp.material = d.material;
            layout.groups ~= grp;
            keyGroup[i] = g;
        }
        spheres[i] = meshSpheres[d.mesh].transformed(d.model);
    }
    // Parts of one object take the box around all their spheres.
    Aabb[uint] objectBox;
    bool anyObjectId = false;
    foreach (i, ref d; descs) {
        if (d.objectId != 0) {
            anyObjectId = true;
            immutable s = spheres[i];
            immutable b = Aabb(s.center - Vec3(s.radius, s.radius, s.radius), s.center + Vec3(s.radius, s.radius, s.radius));
            if (auto p = d.objectId in objectBox) *p = p.merge(b);
            else objectBox[d.objectId] = b;
        }
    }
    foreach (i, ref d; descs) {
        if (d.objectId != 0) {
            immutable b = objectBox[d.objectId];
            // Several parts: the sphere of the box; one part keeps its own sphere.
            immutable s = spheres[i];
            if (b.min != s.center - Vec3(s.radius, s.radius, s.radius) || b.max != s.center + Vec3(s.radius, s.radius, s.radius))
                spheres[i] = BoundingSphere.fromAabb(b);
        }
        if (spheres[i].center.x < minX) minX = spheres[i].center.x;
        if (spheres[i].center.z < minZ) minZ = spheres[i].center.z;
    }

    // Cell per instance (row-major, columns from the bounds' width).
    float maxX = -float.infinity;
    foreach (ref s; spheres) if (s.center.x > maxX) maxX = s.center.x;
    immutable uint cellsX = cast(uint)((maxX - minX) / cellSize) + 1;
    auto cellOf = new uint[descs.length];
    foreach (i, ref s; spheres) {
        immutable cx = cast(uint)((s.center.x - minX) / cellSize);
        immutable cz = cast(uint)((s.center.z - minZ) / cellSize);
        cellOf[i] = cz * cellsX + cx;
    }

    // Counting sort by group, then sort each group's slice by (cell, original index).
    immutable size_t groupCount = layout.groups.length;
    auto groupCounts = new size_t[groupCount];
    foreach (g; keyGroup) groupCounts[g]++;
    auto groupOffsets = new size_t[groupCount + 1];
    foreach (g; 0 .. groupCount) groupOffsets[g + 1] = groupOffsets[g] + groupCounts[g];
    auto cursor = groupOffsets[0 .. groupCount].dup;
    auto order = new uint[descs.length];
    foreach (i, g; keyGroup) order[cursor[g]++] = cast(uint) i;

    void sortGroupSlice(size_t g) {
        auto slice = order[groupOffsets[g] .. groupOffsets[g + 1]];
        if (slice.length > 1)
            slice.sort!((a, b) => cellOf[a] != cellOf[b] ? cellOf[a] < cellOf[b] : a < b);
    }
    version (WebAssembly) {
        foreach (g; 0 .. groupCount) sortGroupSlice(g);
    } else {
        if (descs.length >= 8_192 && groupCount > 1) {
            () @trusted {
                import std.parallelism : parallel;
                import std.range : iota;
                foreach (g; parallel(iota(groupCount), 1)) sortGroupSlice(g);
            }();
        } else {
            foreach (g; 0 .. groupCount) sortGroupSlice(g);
        }
    }

    layout.instances = new TexInstanceData[descs.length];
    layout.slotOf = new uint[descs.length];
    layout.spheres = new BoundingSphere[descs.length];
    if (anyObjectId) layout.objectLocal = new BoundingSphere[descs.length];
    auto scales = new float[descs.length];

    void fillRange(size_t lo, size_t hi) {
        foreach (slot; lo .. hi) {
            immutable src = order[slot];
            auto d = &descs[src];
            layout.instances[slot] = TexInstanceData(d.model.m, d.tint.toArray(), d.custom, d.decals);
            layout.slotOf[src] = cast(uint) slot;
            layout.spheres[slot] = spheres[src];
            immutable sc = maxAxisScale(d.model);
            scales[slot] = sc;
            if (d.objectId != 0 && sc > 0) {
                immutable c = d.model.inverse() * Vec4(spheres[src].center.x, spheres[src].center.y,
                                                       spheres[src].center.z, 1);
                layout.objectLocal[slot] = BoundingSphere(Vec3(c.x, c.y, c.z), spheres[src].radius / sc);
            }
        }
    }
    version (WebAssembly) {
        fillRange(0, descs.length);
    } else {
        if (descs.length >= 8_192) {
            enum size_t CHUNK = 4_096;
            immutable size_t chunkCount = (descs.length + CHUNK - 1) / CHUNK;
            () @trusted {
                import std.parallelism : parallel;
                import std.range : iota;
                foreach (ci; parallel(iota(chunkCount), 1)) {
                    immutable size_t lo = ci * CHUNK;
                    immutable size_t hi = lo + CHUNK < descs.length ? lo + CHUNK : descs.length;
                    fillRange(lo, hi);
                }
            }();
        } else {
            fillRange(0, descs.length);
        }
    }

    foreach (slot, src; order) {
        immutable g = keyGroup[src], c = cellOf[src];
        if (layout.ranges.length == 0 || layout.ranges[$ - 1].group != g || layout.ranges[$ - 1].cell != c) {
            StaticRange r;
            r.group = g;
            r.cell = c;
            r.firstInstance = cast(uint) slot;
            r.maxScale = 0;
            layout.ranges ~= r;
        }
        auto r = &layout.ranges[$ - 1];
        r.count++;
        immutable s = layout.spheres[slot];
        r.bounds = r.bounds.merge(Aabb(Vec3(s.center.x - s.radius, s.center.y - s.radius, s.center.z - s.radius),
                                       Vec3(s.center.x + s.radius, s.center.y + s.radius, s.center.z + s.radius)));
        immutable sc = scales[slot];
        if (sc > r.maxScale) r.maxScale = sc;
        if (s.radius > r.maxRadius) r.maxRadius = s.radius;
    }
    uint maxCell = 0;
    foreach (ref r; layout.ranges) if (r.cell > maxCell) maxCell = r.cell;
    layout.cellBounds = new Aabb[maxCell + 1];
    foreach (ref r; layout.ranges)
        layout.cellBounds[r.cell] = layout.cellBounds[r.cell].merge(r.bounds);
    return layout;
}

version (unittest) {
    private StaticInstanceDesc makeProp(uint mesh, uint mat, float x, float z, float s = 1) {
        return StaticInstanceDesc(mesh, mat, Mat4.translation(x, 0, z) * Mat4.scaling(s, s, s));
    }
}

@("staticInstances.layout") @safe unittest {
    BoundingSphere[2] spheres = [BoundingSphere(Vec3(0, 0, 0), 1), BoundingSphere(Vec3(0, 1, 0), 2)];
    StaticInstanceDesc[] descs = [
        makeProp(0, 0, 10, 10),
        makeProp(1, 0, 10, 10),
        makeProp(0, 0, 300, 10),
        makeProp(0, 0, 20, 20, 3),
        makeProp(0, 1, 15, 15),
        makeProp(1, 0, 290, 10),
    ];
    auto layout = buildStaticLayout(descs, spheres[], 128);
    assert(layout.groups.length == 3);
    assert(layout.groups[0].mesh == 0 && layout.groups[0].material == 0);
    assert(layout.groups[1].mesh == 1 && layout.groups[2].material == 1);
    assert(layout.instances.length == 6);
    assert(layout.ranges.length == 5);
    assert(layout.ranges[0].group == 0 && layout.ranges[0].count == 2 && layout.ranges[0].firstInstance == 0);
    assert(layout.ranges[1].group == 0 && layout.ranges[1].firstInstance == 2);
    assert(layout.ranges[2].group == 1 && layout.ranges[2].firstInstance == 3);
    foreach (i; 1 .. layout.ranges.length)
        assert(layout.ranges[i].firstInstance == layout.ranges[i - 1].firstInstance + layout.ranges[i - 1].count);
    assert(layout.ranges[0].maxScale == 3 && layout.ranges[0].maxRadius == 3);
    assert(layout.ranges[0].bounds.max.x == 23 && layout.ranges[0].bounds.min.x == 9);
    assert(layout.slotOf[3] < 2 && layout.instances[layout.slotOf[3]].model[12] == 20);
    assert(layout.instances[layout.slotOf[5]].model[12] == 290);
}

@("staticInstances.objectId") @safe unittest {
    BoundingSphere[2] spheres = [BoundingSphere(Vec3(0, 1, 0), 1), BoundingSphere(Vec3(0, 4, 0), 3)];
    StaticInstanceDesc[] descs = [makeProp(0, 0, 10, 10), makeProp(1, 1, 10, 10), makeProp(0, 0, 50, 10), makeProp(1, 1, 50, 10),
                                  makeProp(0, 2, 90, 10)];
    descs[0].objectId = descs[1].objectId = 7;
    descs[2].objectId = descs[3].objectId = 8;
    auto layout = buildStaticLayout(descs, spheres[], 128);
    auto t0 = layout.spheres[layout.slotOf[0]], c0 = layout.spheres[layout.slotOf[1]];
    assert(t0 == c0 && t0.center.y > 1 && t0.center.y < 4 && t0.radius >= 3);
    assert(layout.spheres[layout.slotOf[2]] == layout.spheres[layout.slotOf[3]]);
    assert(layout.spheres[layout.slotOf[2]] != t0);
    assert(layout.spheres[layout.slotOf[4]] == BoundingSphere(Vec3(90, 1, 10), 1));
    auto local = layout.objectLocal[layout.slotOf[1]];
    assert(local.radius > 0 && layout.objectLocal[layout.slotOf[4]].radius == 0);
    auto back = local.transformed(descs[1].model);
    assert((back.center - c0.center).length < 1e-4f && back.radius == c0.radius);
    assert(layout.ranges[0].bounds == layout.ranges[1].bounds);
}

@("staticInstances.parallelLayout") @safe unittest {
    import std.random : Random, uniform;
    auto rng = Random(13);
    BoundingSphere[3] spheres = [
        BoundingSphere(Vec3(0, 0, 0), 1),
        BoundingSphere(Vec3(0, 2, 0), 2),
        BoundingSphere(Vec3(0, 1, 0), 1.5f),
    ];
    auto descs = new StaticInstanceDesc[9_000];
    foreach (i, ref d; descs) {
        d = makeProp(uniform(0, 3, rng), uniform(0, 2, rng),
                     uniform(-600.0f, 600.0f, rng), uniform(-600.0f, 600.0f, rng),
                     uniform(0.5f, 2.5f, rng));
        if ((i % 3) != 0) d.objectId = cast(uint)(i / 3 + 1);
    }
    auto layout = buildStaticLayout(descs, spheres[], 128);
    assert(layout.instances.length == descs.length);
    assert(layout.objectLocal.length == descs.length);
    size_t total = 0;
    foreach (ri, ref r; layout.ranges) {
        assert(r.firstInstance == total);
        total += r.count;
        if (ri > 0) {
            const prev = &layout.ranges[ri - 1];
            assert(r.group > prev.group || (r.group == prev.group && r.cell > prev.cell));
        }
    }
    assert(total == descs.length);
    foreach (i, ref d; descs) {
        immutable slot = layout.slotOf[i];
        assert(layout.instances[slot].model == d.model.m);
        if (d.objectId != 0) {
            auto back = layout.objectLocal[slot].transformed(d.model);
            assert((back.center - layout.spheres[slot].center).length < 1e-3f);
        } else {
            assert(layout.objectLocal[slot].radius == 0);
        }
    }
}
