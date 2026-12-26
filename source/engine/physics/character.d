module engine.physics.character;

import bindings.box3d;
import core.stdc.float_ : FLT_MAX;
import engine.math.vec : Vec3;
import engine.physics.convert : toB3Pos, toB3Vec3, toEngineVec3;
import engine.physics.queries : defaultPhysicsQueryFilter;
import engine.physics.world : PhysicsWorld;

@safe:

/// Kinematic capsule mover driven by application code (not a rigid body).
/// `position` is the capsule center in world space.
struct CharacterController {
    Vec3 position;
    Vec3 velocity;
    float height = 1.8f;
    float radius = 0.35f;
    float gravity = 15.0f;
    float maxSpeed = 6.0f;
    float acceleration = 30.0f;
    float friction = 4.0f;
    float stopSpeed = 1.0f;
    float minSpeed = 0.01f;
    float jumpSpeed = 5.0f;
    float maxSlopeY = 0.7f;
    /// Prevents gravity and walkable-slope plane clipping from causing downhill/lateral drift.
    bool stabilizeSlopes = true;
    /// Extra horizontal damping (1/s) perpendicular to `wishDir` while grounded (`0` = legacy coasting).
    float lateralFriction = 12.0f;
    /// Maximum downward distance (m) to snap onto walkable ground when following downhill slopes.
    float slopeSnapHeight = 0.25f;
    bool onGround;
    bool clipVelocity = true;

    private bool rising;   // jumped and still going up: ground right below must not cancel the jump
    private bool touching; // a walkable surface touched the capsule in the last move
    private Vec3 groundNormal = Vec3(0.0f, 1.0f, 0.0f);

    enum int planeCapacity = 16;

    this(Vec3 position, float height = 1.8f, float radius = 0.35f) pure nothrow @nogc {
        this.position = position;
        this.height = height;
        this.radius = radius;
    }

    b3Capsule localCapsule() const pure nothrow @nogc {
        immutable half = height * 0.5f;
        immutable inner = half > radius ? (half - radius) : 0.0f;
        b3Capsule capsule;
        capsule.center1 = b3Vec3(0.0f, -inner, 0.0f);
        capsule.center2 = b3Vec3(0.0f, inner, 0.0f);
        capsule.radius = radius;
        return capsule;
    }

    /// Apply wish direction (XZ), optional jump, gravity, then resolve against the world.
    void move(ref PhysicsWorld world, Vec3 wishDir, float dt, bool jump = false) nothrow @nogc @trusted {
        if (dt <= 0.0f)
            return;

        immutable bool wasGrounded = onGround && touching;

        if (onGround) {
            applyGroundFriction(dt);
            if (lateralFriction > 0.0f)
                applyLateralFriction(wishDir, dt);
        }

        immutable wish = flatten(wishDir);
        immutable wishLenSq = wish.x * wish.x + wish.y * wish.y + wish.z * wish.z;
        if (wishLenSq > 1e-12f) {
            import core.stdc.math : sqrtf;
            immutable wishLen = sqrtf(wishLenSq);
            immutable dir = Vec3(wish.x / wishLen, wish.y / wishLen, wish.z / wishLen);
            immutable desiredSpeed = maxSpeed;
            immutable currentSpeed = velocity.x * dir.x + velocity.z * dir.z;
            immutable addSpeed = desiredSpeed - currentSpeed;
            if (addSpeed > 0.0f) {
                float accelSpeed = acceleration * maxSpeed * dt;
                if (accelSpeed > addSpeed)
                    accelSpeed = addSpeed;
                velocity.x += dir.x * accelSpeed;
                velocity.z += dir.z * accelSpeed;
            }
        }

        if (wasGrounded)
            velocity.y = 0.0f;

        immutable jumped = jump && onGround;
        if (jumped) {
            velocity.y = jumpSpeed;
            onGround = false;
            rising = true;
        }

        immutable bool slopeLocked = stabilizeSlopes && wasGrounded && !jumped
            && groundNormal.y >= maxSlopeY;
        if (slopeLocked) {
            immutable horizSq = velocity.x * velocity.x + velocity.z * velocity.z;
            if (horizSq < minSpeed * minSpeed && wishLenSq <= 1e-12f) {
                velocity = Vec3(0.0f, 0.0f, 0.0f);
            } else {
                // Move tangent to the walkable slope without injecting gravity along its normal.
                velocity.y = -(velocity.x * groundNormal.x + velocity.z * groundNormal.z) / groundNormal.y;
            }
        } else {
            velocity.y -= gravity * dt;
        }

        immutable start = position;
        immutable target = position + velocity * dt;
        immutable landed = solveMove(world, target, slopeLocked);

        if (!clipVelocity && dt > 0.0f)
            velocity = (position - start) * (1.0f / dt);

        if (slopeLocked && !touching && slopeSnapHeight > 0.0f)
            snapToGround(world);

        if (velocity.y <= 0.0f || (landed && !jumped))
            rising = false;
        if (rising)
            onGround = false;
        else if (!touching)
            updateGroundState(world);
    }

    /// Direct kinematic displacement with collision resolution (no wish accel).
    void moveDelta(ref PhysicsWorld world, Vec3 desiredDelta) nothrow @nogc @trusted {
        immutable target = position + desiredDelta;
        rising = false;
        solveMove(world, target, false);
        updateGroundState(world);
    }

private:
    void applyGroundFriction(float dt) nothrow @nogc {
        immutable speed = horizontalSpeed(velocity);
        if (speed < minSpeed) {
            velocity.x = 0.0f;
            velocity.z = 0.0f;
            return;
        }
        immutable control = speed < stopSpeed ? stopSpeed : speed;
        immutable drop = control * friction * dt;
        immutable newSpeed = speed - drop;
        if (newSpeed <= 0.0f) {
            velocity.x = 0.0f;
            velocity.z = 0.0f;
            return;
        }
        immutable scale = newSpeed / speed;
        velocity.x *= scale;
        velocity.z *= scale;
    }

    void applyLateralFriction(Vec3 wishDir, float dt) nothrow @nogc {
        immutable wish = flatten(wishDir);
        immutable wishLenSq = wish.x * wish.x + wish.y * wish.y + wish.z * wish.z;
        if (wishLenSq <= 1e-12f)
            return;
        import core.stdc.math : sqrtf;
        immutable invLen = 1.0f / sqrtf(wishLenSq);
        immutable dirX = wish.x * invLen;
        immutable dirZ = wish.z * invLen;
        immutable along = velocity.x * dirX + velocity.z * dirZ;
        immutable latX = velocity.x - dirX * along;
        immutable latZ = velocity.z - dirZ * along;
        float damp = 1.0f - lateralFriction * dt;
        if (damp < 0.0f)
            damp = 0.0f;
        velocity.x = dirX * along + latX * damp;
        velocity.z = dirZ * along + latZ * damp;
    }

    /// Returns true when the velocity was pointing into a walkable surface (before being clipped by it).
    bool solveMove(ref PhysicsWorld world, Vec3 target, bool slopeLocked) nothrow @nogc @trusted {
        auto filter = defaultPhysicsQueryFilter();
        b3Capsule mover = localCapsule();
        b3CollisionPlane[planeCapacity] planes;
        b3CollisionPlane[planeCapacity] steepPlanes;
        PlaneGatherCtx gather;
        gather.planes = planes.ptr;
        gather.capacity = planeCapacity;

        enum int maxIterations = 5;
        enum float tolerance = 0.01f;
        int steepCount = 0;
        bool hitWalkable = false;
        Vec3 bestNormal = groundNormal;
        float bestNormalY = -1.0f;

        foreach (_; 0 .. maxIterations) {
            gather.count = 0;
            b3World_CollideMoverD(world.handle, toB3Pos(position), &mover, filter,
                &planeResultThunk, &gather);

            steepCount = 0;
            foreach (i; 0 .. gather.count) {
                immutable n = planes[i].plane.normal;
                if (n.y >= maxSlopeY) {
                    hitWalkable = true;
                    if (n.y > bestNormalY) {
                        bestNormalY = n.y;
                        bestNormal = toEngineVec3(n);
                    }
                } else {
                    steepPlanes[steepCount++] = planes[i];
                }
            }

            immutable targetDelta = toB3Vec3(target - position);
            b3Vec3 delta;
            if (stabilizeSlopes && slopeLocked && steepCount < gather.count) {
                // Resolve walls/steep planes normally, then lift along +Y for walkable slopes
                // so horizontal movement never slides sideways along a cross-slope normal.
                if (steepCount > 0) {
                    b3PlaneSolverResult steepRes = b3SolvePlanesD(targetDelta, steepPlanes.ptr, steepCount);
                    delta = steepRes.delta;
                } else {
                    delta = targetDelta;
                }
                foreach (i; 0 .. gather.count) {
                    immutable pl = planes[i].plane;
                    if (pl.normal.y < maxSlopeY)
                        continue;
                    immutable reqY = (pl.offset - delta.x * pl.normal.x - delta.z * pl.normal.z) / pl.normal.y;
                    if (reqY > delta.y)
                        delta.y = reqY;
                }
            } else {
                b3PlaneSolverResult result = b3SolvePlanesD(targetDelta, planes.ptr, gather.count);
                delta = result.delta;
            }

            immutable fraction = b3World_CastMoverD(world.handle, toB3Pos(position), &mover, delta,
                filter, null, null);
            delta.x *= fraction;
            delta.y *= fraction;
            delta.z *= fraction;

            position = position + toEngineVec3(delta);

            immutable lenSq = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
            if (lenSq < tolerance * tolerance)
                break;
        }

        onGround = false;
        bool landed = false;
        immutable unclipped = velocity;
        foreach (i; 0 .. gather.count) {
            immutable n = planes[i].plane.normal;
            if (n.y >= maxSlopeY) {
                onGround = true;
                if (unclipped.x * n.x + unclipped.y * n.y + unclipped.z * n.z <= 0.0f)
                    landed = true;
            }
        }
        if (hitWalkable)
            groundNormal = bestNormal;
        touching = onGround;

        if (clipVelocity && gather.count > 0) {
            if (stabilizeSlopes && onGround) {
                if (steepCount > 0)
                    velocity = toEngineVec3(b3ClipVectorD(toB3Vec3(velocity), steepPlanes.ptr, steepCount));
                // Keep velocity tangent to the walkable ground normal so landing/steps don't carry vertical drag.
                if (groundNormal.y >= maxSlopeY) {
                    immutable horizSq = velocity.x * velocity.x + velocity.z * velocity.z;
                    if (horizSq < minSpeed * minSpeed && velocity.y < 0.0f)
                        velocity.y = 0.0f;
                    else
                        velocity.y = -(velocity.x * groundNormal.x + velocity.z * groundNormal.z) / groundNormal.y;
                }
            } else {
                velocity = toEngineVec3(b3ClipVectorD(toB3Vec3(velocity), planes.ptr, gather.count));
            }
        }
        return landed;
    }

    void snapToGround(ref PhysicsWorld world) nothrow @nogc @trusted {
        import engine.physics.queries : castRayClosest;
        auto filter = defaultPhysicsQueryFilter();
        b3Capsule mover = localCapsule();
        immutable down = b3Vec3(0.0f, -slopeSnapHeight, 0.0f);
        immutable fraction = b3World_CastMoverD(world.handle, toB3Pos(position), &mover, down, filter, null, null);
        if (fraction >= 1.0f)
            return;
        immutable feet = position + Vec3(0.0f, mover.center1.y, 0.0f);
        immutable hit = castRayClosest(world, feet, Vec3(0.0f, -1.0f, 0.0f), radius + slopeSnapHeight + 0.1f);
        if (!hit.hit || hit.normal.y < maxSlopeY)
            return;
        position.y -= slopeSnapHeight * fraction;
        onGround = true;
        touching = true;
        groundNormal = hit.normal;
    }

    void updateGroundState(ref PhysicsWorld world) nothrow @nogc @trusted {
        // Short downward ray from bottom sphere to detect support.
        immutable capsule = localCapsule();
        immutable feet = position + Vec3(0.0f, capsule.center1.y, 0.0f);
        import engine.physics.queries : castRayClosest;
        immutable hit = castRayClosest(world, feet, Vec3(0.0f, -1.0f, 0.0f), radius * 1.5f);
        if (hit.hit && hit.normal.y >= maxSlopeY) {
            onGround = true;
            groundNormal = hit.normal;
        }
    }
}

private struct PlaneGatherCtx {
    b3CollisionPlane* planes;
    int capacity;
    int count;
}

private extern(C) bool planeResultThunk(b3ShapeId shapeId, const(b3PlaneResult)* results, int planeCount, void* context)
    nothrow @nogc @trusted {
    auto ctx = cast(PlaneGatherCtx*) context;
    if (ctx is null || results is null)
        return false;

    foreach (i; 0 .. planeCount) {
        if (ctx.count >= ctx.capacity)
            return false;
        ctx.planes[ctx.count] = b3CollisionPlane(results[i].plane, FLT_MAX, 0.0f, true);
        ctx.count += 1;
    }
    // silence unused
    cast(void) shapeId;
    return true;
}

private Vec3 flatten(Vec3 v) pure nothrow @nogc {
    return Vec3(v.x, 0.0f, v.z);
}

private float horizontalSpeed(Vec3 v) nothrow @nogc {
    import core.stdc.math : sqrtf;
    return sqrtf(v.x * v.x + v.z * v.z);
}

@("character: a jump reaches its full height and lands; no ground friction in the air")
@safe unittest {
    import engine.physics.body : createStaticBox;
    auto world = PhysicsWorld.createDefault();
    createStaticBox(world, Vec3(0, -0.5f, 0), Vec3(50, 0.5f, 50));
    world.step(1.0f / 60.0f, 4);
    auto c = CharacterController(Vec3(0, 1.0f, 0));
    foreach (_; 0 .. 60) c.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    assert(c.onGround);
    immutable base = c.position.y;

    float apex = base;
    int airFrames;
    c.move(world, Vec3(1, 0, 0), 1.0f / 60.0f, true);
    foreach (_; 0 .. 60) {
        if (c.onGround) break;
        airFrames++;
        if (c.position.y > apex) apex = c.position.y;
        c.move(world, Vec3(1, 0, 0), 1.0f / 60.0f);
    }
    assert(apex - base > 0.75f && apex - base < 0.9f); // v^2 / 2g = 0.83 m
    assert(airFrames > 30 && airFrames < 45 && c.onGround);
    foreach (_; 0 .. 30) c.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    import std.math : abs;
    assert(c.onGround && abs(c.position.y - base) < 0.03f);

    // Coasting in the air keeps its horizontal speed.
    auto air = CharacterController(Vec3(0, 30, 0));
    air.velocity = Vec3(4, 0, 0);
    foreach (_; 0 .. 20) air.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    assert(abs(air.velocity.x - 4) < 1e-3f);
}

@("character: standing and walking across/up/down a 25-degree slope has no lateral drift")
@safe unittest {
    import engine.math.quat : Quat;
    import engine.physics.body : createStaticBox;
    import std.math : abs, PI;

    auto world = PhysicsWorld.createDefault();
    immutable tilt = 25.0f * (cast(float) PI / 180.0f);
    // Tilted slab: normal leans toward +X (n.x ~ 0.4226, n.y ~ 0.9063).
    createStaticBox(world, Vec3(0, 0, 0), Vec3(40, 0.5f, 40), Quat.fromAxisAngle(Vec3(0, 0, 1), -tilt));
    world.step(1.0f / 60.0f, 4);

    // 1. Standing still on the slope: no downhill creep.
    auto stand = CharacterController(Vec3(0, 2.0f, 0));
    foreach (_; 0 .. 60) stand.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    assert(stand.onGround);
    immutable startX = stand.position.x;
    foreach (_; 0 .. 60) stand.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    assert(abs(stand.position.x - startX) < 0.01f, "standing still must not creep downhill");

    // 2. Walking straight across the cross-slope along -Z: no lateral drift in X.
    auto cross = CharacterController(Vec3(0, 2.0f, 0));
    foreach (_; 0 .. 60) cross.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    immutable crossX0 = cross.position.x;
    immutable crossZ0 = cross.position.z;
    foreach (_; 0 .. 120) cross.move(world, Vec3(0, 0, -1), 1.0f / 60.0f);
    assert(cross.position.z - crossZ0 < -4.0f, "must advance steadily along -Z");
    assert(abs(cross.position.x - crossX0) < 0.05f, "must not drift sideways down the cross-slope");
    assert(cross.onGround);

    // 3. Walking straight uphill (-X) and downhill (+X): stays grounded with zero Z drift.
    auto ramp = CharacterController(Vec3(0, 2.0f, 0));
    foreach (_; 0 .. 60) ramp.move(world, Vec3(0, 0, 0), 1.0f / 60.0f);
    immutable rampY0 = ramp.position.y;
    immutable rampZ0 = ramp.position.z;
    foreach (_; 0 .. 60) ramp.move(world, Vec3(-1, 0, 0), 1.0f / 60.0f);
    assert(ramp.position.y > rampY0 + 1.0f && ramp.onGround, "must climb ramp smoothly");
    immutable rampYTop = ramp.position.y;
    foreach (_; 0 .. 60) ramp.move(world, Vec3(1, 0, 0), 1.0f / 60.0f);
    assert(ramp.position.y < rampYTop - 1.0f && ramp.onGround, "must descend ramp smoothly");
    assert(abs(ramp.position.z - rampZ0) < 0.02f);
}
