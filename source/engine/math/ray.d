/// Screen-space picking helpers — unproject pixels to world-space rays.
module engine.math.ray;

import engine.math.vec : Vec3, Vec4;
import engine.math.mat : Mat4;
import std.math : sqrt;

@safe:

/// Infinite ray in world space.
struct Ray {
    Vec3 origin;
    Vec3 direction; /// Unit direction.
}

/// Build a world-space ray from a screen pixel through the camera frustum.
///
/// Screen origin is top-left (SDL / typical window coords). `viewProj` is the
/// combined view × projection matrix (column-major). Uses WebGPU NDC Z in [0,1]
/// and detects reverse-Z perspective (`inv.m[11] > 0`).
Ray screenToWorldRay(float mx, float my, float width, float height, Mat4 viewProj) {
    immutable ndcX = (mx / width) * 2.0f - 1.0f;
    immutable ndcY = 1.0f - (my / height) * 2.0f; // flip Y (screen down → NDC up)

    immutable inv = viewProj.inverse();
    immutable bool revZ = inv.m[11] > 0.0f;
    immutable float nearZ = revZ ? 1.0f : 0.0f;
    immutable float farZ  = revZ ? 0.0f : 1.0f;
    auto nearH = inv * Vec4(ndcX, ndcY, nearZ, 1.0f);
    auto farH  = inv * Vec4(ndcX, ndcY, farZ,  1.0f);

    if (nearH.w != 0) {
        immutable iw = 1.0f / nearH.w;
        nearH = Vec4(nearH.x * iw, nearH.y * iw, nearH.z * iw, 1.0f);
    }
    if (farH.w != 0) {
        immutable iw = 1.0f / farH.w;
        farH = Vec4(farH.x * iw, farH.y * iw, farH.z * iw, 1.0f);
    }

    immutable origin = Vec3(nearH.x, nearH.y, nearH.z);
    immutable dx = farH.x - origin.x;
    immutable dy = farH.y - origin.y;
    immutable dz = farH.z - origin.z;
    immutable lenSq = dx * dx + dy * dy + dz * dz;
    Vec3 dir;
    if (lenSq > 0) {
        immutable invLen = 1.0f / sqrt(lenSq);
        dir = Vec3(dx * invLen, dy * invLen, dz * invLen);
    }
    return Ray(origin, dir);
}

@("ray.screenToWorldRay.forwardAndReverseZ") unittest {
    import std.math : abs;
    immutable view = Mat4.lookAt(Vec3(0, 0, 0), Vec3(0, 0, -1), Vec3(0, 1, 0));
    foreach (vp; [
        Mat4.perspective(1.0f, 16.0f / 9.0f, 0.5f, 200.0f) * view,
        Mat4.perspectiveReversed(1.0f, 16.0f / 9.0f, 0.5f, 200.0f) * view,
    ]) {
        immutable r = screenToWorldRay(400.0f, 300.0f, 800.0f, 600.0f, vp);
        assert(abs(r.origin.x) < 1e-4f && abs(r.origin.y) < 1e-4f);
        assert(abs(r.origin.z + 0.5f) < 1e-3f);
        assert(r.direction.z < -0.999f);
    }
}
