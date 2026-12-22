//! Not upstream (tangency-labs/solidcore#3466, T-6921): a convex blend refused because its
//! contact line on a flat face runs off that face across a concave edge into the wall standing
//! on it ([`RoomReason::RunsIntoMaterial`](crate::RoomReason::RunsIntoMaterial)), or because
//! that face narrows to a point where the wall's foot touches the blended edge
//! ([`Error::FaceClosesToPoint`]), built as the part is drawn: the blend on the part without
//! the wall's solid, the part's material within the wall carried on through the face given
//! back.
//!
//! The kernel plans it ([`solidcore::blend::round_into_wall`]: each wall loop the blend runs
//! into, as a column square to the face); here the steps are built with the booleans: each
//! column below the face cut from the part, the blend on what is left, and the part's material
//! within each whole column joined back on. Inside a column the result is the part as it was;
//! outside, the blend on the part without the walls: the blend keeps its size and stops on the
//! walls carried on.
//!
//! A wall standing on a sphere is planned apart ([`plan_on_spheres`]) and has no column: its
//! solid (the part within a box round its foot, less the ball) is cut from the part, and carried
//! on by moving its faces on the sphere into the ball ([`crate::offset::offset_faces`]). Where
//! the whole solid is not carried on, a wall of it never reaching that deep under the sphere,
//! the part of it with the foot the round reaches is taken in its place, cut off along the
//! plan's plane ([`SphereWall::near`]); the rest of the wall stays on the part through the
//! blend, which is refused if it runs into it, and the result has no face on that plane, or
//! the round reached past it under the sphere and nothing is built.
//!
//! The part is enough where the walls run along one line `d` and the plane holds `d`, which is
//! when the plan gives a plane. The wall's solid carried on is then the walls' cross-section
//! swept on along `d`: the near part carried on and the rest carried on, each on its own side
//! of the plane. (The rest has walls that never reach the round's depth under the sphere, or
//! the whole would have been carried on: such a wall is taken as carried on to where it is
//! deepest, not on through the ball.) After the round is built, what the body had behind the plane, where the rest
//! carried on can lie ([`solidcore::blend::round_into_wall::NearCut::behind`]), less what it
//! has there now is seen to be empty (a boolean; one that fails refuses the round). So the
//! round took nothing within the rest carried on, and what it took in front of the plane is
//! cut by the near part carried on as it would be by the whole. The plan takes each wall's
//! direction from its normal at the middle of its foot, within 15 degrees of square to `d`.
//! (ARGUED for walls that are not swept along `d` exactly, lofted ones: within that angle a
//! wall of the rest, carried on, may cross the plane, and one normal does not bound a wall.)

use solidcore::blend::round_into_wall::{
    on_feet, on_near_cut_face, plan, plan_on_spheres, sphere_faces, SphereWall, WallColumn,
    WallPiece,
};
use solidcore::geom::attribute::{ids, Attribute, AttributeHandle, AttributeHandlers, Behavior};
use solidcore::{EntityRef, Vec3};

use super::{
    blend_expect, blend_impl_in, done, edge_point, Blend, BlendOptions, Corners, InTurn, SplitEnds,
};
use crate::session::with_body;
use crate::sweep::Curve;
use crate::{Body, BooleanOp, Error, Result};

/// The attribute id of the faces the blend on the part without its walls made, carried
/// through the join that gives the walls back; below [`super::past_opening`]'s.
const INTO_WALL_MADE_ID: u64 = ids::USER_1 - 9;

/// The mark of [`INTO_WALL_MADE_ID`].
#[derive(Debug, Clone, PartialEq)]
struct IntoWallMade;

impl AttributeHandlers for IntoWallMade {}

fn a3(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// A planned piece as the sweep's curve.
fn curve(piece: &WallPiece) -> Curve {
    match piece {
        WallPiece::Line { a, b } => Curve::Line {
            start: a3(*a),
            end: a3(*b),
        },
        WallPiece::Arc {
            center,
            axis,
            reference,
            radius,
            sweep,
        } => Curve::Arc {
            center: a3(*center),
            axis: a3(*axis),
            reference: a3(*reference),
            radius: *radius,
            start: 0.0,
            end: *sweep,
        },
        WallPiece::Nurbs {
            degree,
            points,
            knots,
        } => Curve::Nurbs {
            degree: *degree,
            points: points.clone(),
            knots: knots.clone(),
        },
    }
}

/// `profile` swept `distance` along `up`, capped.
fn swept(profile: &[Curve], up: Vec3, distance: f64) -> Result<Body> {
    crate::sweep::extrude(
        profile,
        a3(up),
        distance,
        0.0,
        crate::sweep::DraftCorner::default(),
        true,
    )
}

/// The convex blend `kind` of `each` (one size) on the edges at `edges` of `body` (through
/// `order`), refused as running into a wall standing on a face beside it, built as the module
/// says. `body` takes the result; the faces the blend made, by index in its face list. `None`,
/// `body` untouched, where the kernel plans no wall, a sweep or a boolean gives nothing, the
/// edges are not found again without the walls, or the blend there is refused.
///
/// `leaning_only`: build only where a planned wall leans over its face (T-7242), for a blend
/// refused for no room.
///
/// # Errors
/// The blend's cancellation, the session running out of fuel, and [`Error::ChangedMeanwhile`]
/// where `body` changed while this was built.
pub(super) fn blend_into_walls(
    body: &Body,
    order: Option<&crate::Order>,
    kind: Blend,
    edges: &[usize],
    each: &[f64],
    options: BlendOptions,
    leaning_only: bool,
    split: SplitEnds,
) -> Result<Option<Vec<usize>>> {
    let Some(&size) = each.first() else {
        return Ok(None);
    };
    if each.iter().any(|&r| r != size) || !matches!(kind, Blend::Round | Blend::Chamfer) {
        return Ok(None);
    }
    let (snapshot, copied_order, seen) = if let Some(o) = order {
        let (copy, mapped, seen) = body.copy_counted_with_order(o)?;
        (copy, Some(mapped), seen)
    } else {
        let (copy, seen) = body.copy_counted()?;
        (copy, None, seen)
    };
    let planned = with_body("blend_into_walls", &snapshot, |k, b| {
        let edge_order = copied_order
            .as_ref()
            .map_or_else(|| b.edge_list().to_vec(), |o| o.edges.clone());
        let mut picked = Vec::with_capacity(edges.len());
        for &i in edges {
            match edge_order.get(i) {
                Some(&e) if b.edge_list().contains(&e) => picked.push(e),
                _ => return Ok(Ok(None)),
            }
        }
        // convex edges only: a blend that adds material is the overflow's, not this
        for &e in &picked {
            if solidcore::blend::fillet_solver::p5::is_concave_edge(k, b, e)? {
                return Ok(Ok(None));
            }
        }
        let columns = plan(k, b, &picked, size)?;
        // walls on a sphere: a round's only, and not where there was no room on a flat face
        let spheres = if kind == Blend::Round && !leaning_only {
            plan_on_spheres(k, b, &picked, size)?
        } else {
            Vec::new()
        };
        if columns.is_empty() && spheres.is_empty() {
            return Ok(Ok(None));
        }
        // (T-7242) a blend refused for no room on its face is built here only where a wall
        // leans over that face: a refusal beside walls square to it stands
        if leaning_only && !columns.iter().any(WallColumn::leans) {
            return Ok(Ok(None));
        }
        let mut mids = Vec::with_capacity(picked.len());
        for &e in &picked {
            match edge_point(k, b, e)? {
                Some(p) => mids.push(p),
                None => return Ok(Ok(None)),
            }
        }
        let expect = blend_expect(k, b, options.contract)?.judged_by(options.judge);
        Ok(Ok::<_, Error>(Some((columns, spheres, mids, expect))))
    })??;
    let Some((columns, spheres, mids, expect)) = planned else {
        return Ok(None);
    };
    let built = if columns.is_empty() {
        None
    } else {
        match build(
            &snapshot,
            &columns,
            &[],
            &mids,
            expect,
            kind,
            size,
            options,
            split,
        ) {
            Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => return Err(e),
            Ok(Some(built)) => Some(built),
            Ok(None) | Err(_) => None,
        }
    };
    // (T-7242) the open runs' columns are new: where they fail (a boolean or the blend on the
    // part without them), the closed loops' columns alone, as before them; the refusal stands
    // only where those refuse too
    let built = match built {
        Some(built) => Some(built),
        None if columns.iter().any(|c| !c.half_spaces.is_empty()) => {
            let closed: Vec<WallColumn> = columns
                .iter()
                .filter(|c| c.half_spaces.is_empty())
                .cloned()
                .collect();
            if closed.is_empty() || leaning_only {
                None
            } else {
                match build(
                    &snapshot,
                    &closed,
                    &[],
                    &mids,
                    expect,
                    kind,
                    size,
                    options,
                    split,
                ) {
                    Err(e) if spheres.is_empty() => return Err(e),
                    Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => return Err(e),
                    Ok(built) => built,
                    Err(_) => None,
                }
            }
        }
        None => None,
    };
    // walls on a sphere, with the flat faces' columns: only where those alone do not build
    let built = match built {
        None if !spheres.is_empty() => build(
            &snapshot, &columns, &spheres, &mids, expect, kind, size, options, split,
        )?,
        built => built,
    };
    let Some((out, made)) = built else {
        return Ok(None);
    };
    if !body.take_from_unchanged(&out, seen) {
        return Err(Error::ChangedMeanwhile);
    }
    Ok(Some(made))
}

// whether the tests force the build with open runs' columns to fail, to check the fallback to
// the closed loops' columns
#[cfg(test)]
thread_local! {
    static FAIL_OPEN_RUNS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    // how many builds FAIL_OPEN_RUNS failed
    static FAILED_OPEN_RUNS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The rectangle through `corners` as a sweep's profile.
fn rectangle([c0, c1, c2, c3]: [Vec3; 4]) -> Vec<Curve> {
    [(c0, c1), (c1, c2), (c2, c3), (c3, c0)]
        .into_iter()
        .map(|(a, b)| Curve::Line {
            start: a3(a),
            end: a3(b),
        })
        .collect()
}

/// The solid of the wall `wall` standing on a sphere of `snapshot`, outside the ball, and the
/// same solid carried on into the ball; and whether they are only a part of the wall's solid.
/// Where the whole solid is not carried on (a wall of it that leans, far from the rim, may
/// never reach that deep under the sphere) and the plan gives a plane that parts off the foot
/// the round reaches ([`SphereWall::near`]), the part of the solid on that side of the plane and
/// that part carried on. `None` where the solid is not the wall's alone (another piece of the
/// part, or an outline on the sphere off the wall's feet), or the offset that carries it on is
/// refused, as one whose walls have no certified extension is.
fn carried_into_ball(snapshot: &Body, wall: &SphereWall) -> Result<Option<(Body, Body, bool)>> {
    let boxed = swept(&rectangle(wall.box_corners), wall.up, wall.height)?;
    let Some(near) = crate::boolean::boolean(snapshot.copy()?, boxed, BooleanOp::Intersect)? else {
        return Ok(None);
    };
    let ball = crate::make_sphere(a3(wall.center), wall.radius)?;
    let Some(stump) = crate::boolean::boolean(near, ball, BooleanOp::Subtract)? else {
        return Ok(None);
    };
    match carried_on(snapshot, wall, &stump, false)? {
        Carried::On(carried) => return Ok(Some((stump, *carried, false))),
        Carried::NotAlone => return Ok(None),
        Carried::Refused => {}
    }
    let Some(cut) = wall.near else {
        return Ok(None);
    };
    let half = swept(&rectangle(cut.corners), cut.normal, cut.reach)?;
    let Some(part) = crate::boolean::boolean(stump, half, BooleanOp::Intersect)? else {
        return Ok(None);
    };
    Ok(match carried_on(snapshot, wall, &part, true)? {
        Carried::On(carried) => Some((part, *carried, true)),
        Carried::NotAlone | Carried::Refused => None,
    })
}

/// What [`carried_on`] makes of a wall's solid.
enum Carried {
    /// The solid carried on into the ball.
    On(Box<Body>),
    /// The solid is not the wall's alone.
    NotAlone,
    /// The offset that carries it on is refused.
    Refused,
}

/// `stump`, the solid of `wall` outside the ball or (`cut`) its part on the near side of
/// [`SphereWall::near`]'s plane, carried on into the ball: its faces on the sphere moved inwards
/// by [`SphereWall::depth`]. [`Carried::NotAlone`] where it is more than one solid or its outline
/// on the sphere leaves the wall's feet (`snapshot`'s) and the plane.
fn carried_on(snapshot: &Body, wall: &SphereWall, stump: &Body, cut: bool) -> Result<Carried> {
    if stump.solid_count()? != 1 {
        return Ok(Carried::NotAlone);
    }
    let (_, order) = stump.to_record()?;
    let (faces, outline) = with_body("blend_into_walls", stump, |k, b| {
        let (on, outline) = sphere_faces(k, b, wall)?;
        let at: Vec<usize> = order
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| on.contains(f))
            .map(|(i, _)| i)
            .collect();
        Ok(Ok::<_, Error>((at, outline)))
    })??;
    if faces.is_empty() || outline.is_empty() {
        return Ok(Carried::NotAlone);
    }
    // the outline off the cut
    let outline: Vec<_> = outline
        .into_iter()
        .filter(|p| !(cut && wall.on_near_cut(*p)))
        .collect();
    let alone = with_body("blend_into_walls", snapshot, |k, b| {
        Ok(Ok::<_, Error>(on_feet(k, b, wall, &outline)?))
    })??;
    if outline.is_empty() || !alone {
        return Ok(Carried::NotAlone);
    }
    let carried = stump.copy()?;
    let (_, order) = carried.to_record()?;
    match crate::offset::offset_faces(&carried, &order, &faces, wall.depth) {
        Ok(()) => Ok(Carried::On(Box::new(carried))),
        Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => Err(e),
        Err(_) => Ok(Carried::Refused),
    }
}

/// [`blend_into_walls`]'s steps for the planned `columns` and the walls on `spheres`, on a copy
/// of `snapshot`: the part without the walls, the blend there through the edges at `mids`, the
/// walls given back. The body built and the faces the blend made, by index in its face list;
/// `None` where a sweep or a boolean gives nothing, a wall on a sphere is not carried on, the
/// edges are not found again or the blend there is refused.
#[allow(clippy::too_many_arguments)]
fn build(
    snapshot: &Body,
    columns: &[WallColumn],
    spheres: &[SphereWall],
    mids: &[[f64; 3]],
    expect: crate::body::Expect,
    kind: Blend,
    size: f64,
    options: BlendOptions,
    split: SplitEnds,
) -> Result<Option<(Body, Vec<usize>)>> {
    #[cfg(test)]
    if FAIL_OPEN_RUNS.with(std::cell::Cell::get)
        && columns.iter().any(|c| !c.half_spaces.is_empty())
    {
        FAILED_OPEN_RUNS.with(|n| n.set(n.get() + 1));
        return Ok(None);
    }
    // the part without the walls' solids: each column's box below the face cut away (all of
    // the part on that side within it, the walls' solids and anything else, given back whole at
    // the end: no side of the box lies on a wall, so the cut meets no wall along a face); and
    // what the part has within each column above the face
    let mut without = snapshot.copy()?;
    let mut back = Vec::new();
    // (T-7242) the pieces of the leaning walls' columns, joined to one another as they come
    // (small bodies) and joined to the part once at the end: one boolean with the whole part
    // in place of one per piece
    let mut leaning: Option<Body> = None;
    for column in columns {
        let [c0, c1, c2, c3] = column.box_corners;
        let rect: Vec<Curve> = [(c0, c1), (c1, c2), (c2, c3), (c3, c0)]
            .into_iter()
            .map(|(a, b)| Curve::Line {
                start: a3(a),
                end: a3(b),
            })
            .collect();
        let boxed = swept(&rect, column.up, column.below)?;
        if let Some(under) =
            crate::boolean::boolean(snapshot.copy()?, boxed.copy()?, BooleanOp::Intersect)?
        {
            if column.half_spaces.is_empty() {
                back.push(under);
            } else {
                leaning = match leaning {
                    None => Some(under),
                    Some(acc) => {
                        let Some(joined) = crate::boolean::boolean(acc, under, BooleanOp::Union)?
                        else {
                            return Ok(None);
                        };
                        Some(joined)
                    }
                };
            }
        }
        let Some(cut) = crate::boolean::boolean(without, boxed, BooleanOp::Subtract)? else {
            return Ok(None);
        };
        without = cut;
        let profile: Vec<Curve> = column.pieces.iter().map(curve).collect();
        // (T-7242) an open run of planar walls at any slope, each carried on along its own
        // slope: the box's slab below the face, cut to every wall's half-space on its material
        // side, so the column has the outline of the box cut above
        let mut above = if column.half_spaces.is_empty() {
            swept(&profile, column.up, column.above)?
        } else {
            let down: Vec<Curve> = [(c0, c1), (c1, c2), (c2, c3), (c3, c0)]
                .into_iter()
                .map(|(a, b)| Curve::Line {
                    start: a3(a - column.up * column.above),
                    end: a3(b - column.up * column.above),
                })
                .collect();
            let slab = swept(&down, column.up, column.above)?;
            // the walls' material: the common part of their half-spaces where they bound a
            // convex piece, their union where the run wraps round a gap
            let mut walls: Option<Body> = None;
            for h in &column.half_spaces {
                let pieces: Vec<Curve> = h.pieces.iter().map(curve).collect();
                let half = swept(&pieces, h.slope, h.length)?;
                walls = match walls {
                    None => Some(half),
                    Some(acc) => {
                        let op = if column.convex {
                            BooleanOp::Intersect
                        } else {
                            BooleanOp::Union
                        };
                        let Some(joined) = crate::boolean::boolean(acc, half, op)? else {
                            return Ok(None);
                        };
                        Some(joined)
                    }
                };
            }
            let Some(walls) = walls else {
                return Ok(None);
            };
            let Some(col) = crate::boolean::boolean(slab, walls, BooleanOp::Intersect)? else {
                return Ok(None);
            };
            col
        };
        if column.outside {
            // (T-7366) a cavity's walls stand outside its floor's outline: the column is the
            // material outside the loop, the box's outline less the loop, through the face
            let below_face = column.up * column.above;
            let moved: Vec<Curve> = [(c0, c1), (c1, c2), (c2, c3), (c3, c0)]
                .into_iter()
                .map(|(a, b)| Curve::Line {
                    start: a3(a - below_face),
                    end: a3(b - below_face),
                })
                .collect();
            let whole = swept(&moved, column.up, column.above)?;
            let Some(ring) = crate::boolean::boolean(whole, above, BooleanOp::Subtract)? else {
                return Ok(None);
            };
            above = ring;
        }
        if let Some(over) = crate::boolean::boolean(snapshot.copy()?, above, BooleanOp::Intersect)?
        {
            if column.half_spaces.is_empty() {
                back.push(over);
            } else {
                leaning = match leaning {
                    None => Some(over),
                    Some(acc) => {
                        let Some(joined) = crate::boolean::boolean(acc, over, BooleanOp::Union)?
                        else {
                            return Ok(None);
                        };
                        Some(joined)
                    }
                };
            }
        }
    }
    // a wall on a sphere: its solid outside the ball cut away, so the sphere runs on across its
    // foot, and what the part has within that solid carried on into the ball; `parted`, the
    // walls only a part of whose solid is cut away and carried on
    let mut parted: Vec<&SphereWall> = Vec::new();
    for wall in spheres {
        let Some((stump, carried, part)) = carried_into_ball(snapshot, wall)? else {
            return Ok(None);
        };
        if part {
            parted.push(wall);
        }
        let Some(kept) = crate::boolean::boolean(snapshot.copy()?, carried, BooleanOp::Intersect)?
        else {
            return Ok(None);
        };
        back.push(kept);
        let Some(cut) = crate::boolean::boolean(without, stump, BooleanOp::Subtract)? else {
            return Ok(None);
        };
        without = cut;
    }
    // the picked edges again, through their middles
    let tolerance = columns
        .iter()
        .map(|c| c.tolerance)
        .chain(spheres.iter().map(|w| w.tolerance))
        .fold(0.0_f64, f64::max);
    let found = with_body("blend_into_walls", &without, |k, b| {
        let native = b.edge_list().to_vec();
        let mut at = Vec::new();
        for m in mids {
            let through = solidcore::blend::past_opening::edges_through(
                k,
                b,
                Vec3::new(m[0], m[1], m[2]),
                tolerance,
            )?;
            if through.is_empty() {
                return Ok(Ok::<_, Error>(None));
            }
            for e in through {
                if let Some(i) = native.iter().position(|&n| n == e) {
                    if !at.contains(&i) {
                        at.push(i);
                    }
                }
            }
        }
        Ok(Ok(Some(at)))
    })??;
    let Some(at) = found else {
        return Ok(None);
    };
    let sizes = vec![size; at.len()];
    // the body before the round, to see what the round takes behind a parted wall's plane
    let before = if parted.is_empty() {
        None
    } else {
        Some(without.copy()?)
    };
    // the caller's judge is asked of the body it keeps, the walls given back ([`done`] below)
    let inner = BlendOptions {
        judge: None,
        ..options
    };
    let blended = match blend_impl_in(
        &without,
        None,
        kind,
        &at,
        &sizes,
        &[],
        &[],
        Corners::Filled,
        inner,
        InTurn::Yes,
        split,
    ) {
        Ok(made) => made.made,
        Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => return Err(e),
        Err(_) => return Ok(None),
    };
    with_body("blend_into_walls", &without, |_, b| {
        let faces = b.face_list().to_vec();
        for i in &blended {
            if let Some(&f) = faces.get(*i) {
                b.add_attribute(
                    EntityRef::Face(f),
                    Attribute::application(INTO_WALL_MADE_ID, Behavior::Copy, IntoWallMade),
                )?;
            }
        }
        Ok(Ok::<_, Error>(()))
    })??;
    // a wall carried on in part: the round takes nothing behind the plane that parted it (the
    // module docs). What the body had there before the round, less the body after it, is
    // empty; a boolean that cannot say so refuses the round
    if let Some(before) = before {
        for wall in &parted {
            let Some(cut) = wall.near else {
                return Ok(None);
            };
            let behind = swept(&rectangle(cut.behind), cut.along, cut.length)?;
            let had = match crate::boolean::boolean(before.copy()?, behind, BooleanOp::Intersect) {
                Ok(Some(had)) => had,
                Ok(None) => continue,
                Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => return Err(e),
                Err(_) => return Ok(None),
            };
            match crate::boolean::boolean(had, without.copy()?, BooleanOp::Subtract) {
                Ok(None) => {}
                Err(e @ (Error::Cancelled | Error::OutOfFuel { .. })) => return Err(e),
                Ok(Some(_)) | Err(_) => return Ok(None),
            }
        }
    }
    // the part's material within each column given back
    let mut out = without;
    for kept in back.into_iter().chain(leaning) {
        let Some(joined) = crate::boolean::boolean(out, kept, BooleanOp::Union)? else {
            return Ok(None);
        };
        out = joined;
    }
    let made = with_body("blend_into_walls", &out, |k, b| {
        // a part carried on alone holds all the round takes off within the wall carried on
        // where the plane that parted it bounds nothing of the result: a round that reached
        // past the plane, under the sphere, leaves the part's cut face bare there
        for wall in &parted {
            if on_near_cut_face(k, b, wall)? {
                return Ok(Ok(None));
            }
        }
        if let Err(e) = done(k, b, expect, options.contract)? {
            return Ok(Err(e));
        }
        let mut made = Vec::new();
        for (i, f) in b.face_list().to_vec().into_iter().enumerate() {
            let marks: Vec<AttributeHandle> = b
                .entity_attributes(EntityRef::Face(f))
                .iter()
                .filter(|(_, a)| a.attribute_id() == INTO_WALL_MADE_ID)
                .map(|&(h, _)| h)
                .collect();
            if !marks.is_empty() {
                made.push(i);
            }
            for h in marks {
                b.remove_attribute(EntityRef::Face(f), h)?;
            }
        }
        if made.is_empty() {
            return Ok(Ok(None));
        }
        Ok(Ok(Some(made)))
    })??;
    Ok(made.map(|made| (out, made)))
}

#[cfg(test)]
#[allow(clippy::disallowed_methods)] // the test's closed-form oracle, not ops geometry
mod tests {
    use super::*;
    use crate::sweep::{extrude, DraftCorner};
    use crate::{make_cylinder, session, CheckLevel};
    use solidcore::kernel::UpstreamFixes;

    /// The disc's radius (5 thick, z 0 to 5) and the boss's (3 tall, under the disc, its axis
    /// 5 along x so its foot touches the disc's rim at (10, 0, 0)), as in ops'
    /// `tests/blend.rs` `round_into_wall`.
    const DISC: f64 = 10.0;
    const BOSS: f64 = 5.0;

    /// The disc and boss, and under the disc a block x -8..-5, y -1.5..1.5 hanging 3 with a
    /// 10 degree draft: its four walls lean, so they are an open run's column (half-spaces) in
    /// the plan, beside the boss's closed loop. Its foot is 2 or more from the rim, past a round
    /// of 1, and its walls lean away below the disc: it takes nothing from the rim round.
    fn boss_and_drafted_block() -> Body {
        let disc = make_cylinder([0.0, 0.0, 0.0], DISC, 5.0).unwrap();
        let boss = make_cylinder([BOSS, 0.0, -3.0], BOSS, 3.0).unwrap();
        let corners = [[-8.0, -1.5], [-5.0, -1.5], [-5.0, 1.5], [-8.0, 1.5]];
        let square: Vec<Curve> = (0..4)
            .map(|i| Curve::Line {
                start: [corners[i][0], corners[i][1], 0.0],
                end: [corners[(i + 1) % 4][0], corners[(i + 1) % 4][1], 0.0],
            })
            .collect();
        let block = extrude(
            &square,
            [0.0, 0.0, -1.0],
            3.0,
            10.0_f64.to_radians(),
            DraftCorner::default(),
            true,
        )
        .unwrap();
        let part = crate::boolean::boolean(disc, boss, BooleanOp::Union)
            .unwrap()
            .unwrap();
        crate::boolean::boolean(part, block, BooleanOp::Union)
            .unwrap()
            .unwrap()
    }

    /// The volume a round `r` of the disc's bottom rim takes off, less what lies within the
    /// boss's cylinder carried on up (`tests/blend.rs` `round_into_wall::taken` with its
    /// `round_section`): about the disc's axis the round's section is `r (1 - cos theta)` tall
    /// at `rho = DISC - r (1 - sin theta)`, outside the boss over the angle where
    /// `rho^2 - 2 BOSS rho cos(phi) + BOSS^2 > BOSS^2`. Midpoint rule on 400000 points.
    fn taken(r: f64) -> f64 {
        let angle = |rho: f64| {
            let c = (rho * rho) / (2.0 * BOSS * rho);
            if c >= 1.0 {
                std::f64::consts::TAU
            } else {
                std::f64::consts::TAU - 2.0 * det_acos(c)
            }
        };
        let n = 400_000_u32;
        let mut sum = 0.0;
        for i in 0..n {
            let theta = (f64::from(i) + 0.5) / f64::from(n) * std::f64::consts::FRAC_PI_2;
            let (sin, cos) = (
                solidcore::math::det::sin(theta),
                solidcore::math::det::cos(theta),
            );
            let rho = DISC - r * (1.0 - sin);
            let drho = r * cos * std::f64::consts::FRAC_PI_2;
            sum += rho * angle(rho) * r * (1.0 - cos) * drho;
        }
        sum / f64::from(n)
    }

    fn det_acos(c: f64) -> f64 {
        solidcore::math::det::acos(c)
    }

    /// The index of the disc's bottom rim (through (-10, 0, 0)) in `b`'s edge list.
    fn rim(b: &Body) -> usize {
        with_body("rim", b, |k, brep| {
            let q = Vec3::new(-DISC, 0.0, 0.0);
            for (i, &e) in brep.edge_list().to_vec().iter().enumerate() {
                let d = solidcore::query::api_queries::edge_closest_point(k, brep, e, q)?
                    .closest
                    .distance;
                if d < 1e-9 {
                    return Ok(Ok::<_, Error>(Some(i)));
                }
            }
            Ok(Ok(None))
        })
        .unwrap()
        .unwrap()
        .unwrap()
    }

    /// How deep the plan carries the leg of `b` on for a round of 2 of the flat's rim: `b` is a
    /// ball of radius 17.4 about the origin cut flat at z = 7, with a leg on it, and the rim is
    /// in two edges, through (-rho, 0, 7) and (rho, rho, 7) / sqrt 2, `rho^2 = 17.4^2 - 7^2`.
    fn carried_depths(b: &Body) -> Vec<f64> {
        sphere_walls(b).iter().map(|w| w.depth).collect()
    }

    /// The plan of the walls on the ball of `b` for a round of 2 of the flat's rim, `b` as for
    /// [`carried_depths`].
    fn sphere_walls(b: &Body) -> Vec<SphereWall> {
        with_body("sphere_walls", b, |k, brep| {
            let rho = (17.4_f64 * 17.4 - 49.0).sqrt();
            let d = rho * std::f64::consts::FRAC_1_SQRT_2;
            let mut picked = Vec::new();
            for &e in &brep.edge_list().to_vec() {
                for q in [Vec3::new(-rho, 0.0, 7.0), Vec3::new(d, d, 7.0)] {
                    let near = solidcore::query::api_queries::edge_closest_point(k, brep, e, q)?;
                    if near.closest.distance < 1e-9 && !picked.contains(&e) {
                        picked.push(e);
                    }
                }
            }
            let walls = plan_on_spheres(k, brep, &picked, 2.0)?;
            Ok(Ok::<_, Error>(Some(walls)))
        })
        .unwrap()
        .unwrap()
        .unwrap()
    }

    /// A leg is carried on into the ball as deep as the round's contact with the flat, and a
    /// quarter of the round more, only where the flat holds that contact; two rounds deep where
    /// the round may run over the flat's inner edge.
    ///
    /// The ball of radius 17.4 is cut flat at z = 7 and a leg 12 square stands on it along x.
    /// The round of 2 touches the flat `sqrt(15.4^2 - 5^2) = 14.57` from the axis, so
    /// `sqrt(212.16 + 49) = sqrt(261.16) = 16.16` from the middle: 1.24 under the sphere, and
    /// the flat's rim is 15.93 from the axis.
    ///
    /// - The plain flat has no edge but the rim: `17.4 - sqrt(261.16) + 0.5`.
    /// - A hollow of radius 10 about the middle leaves the flat a ring from
    ///   `sqrt(100 - 49) = 7.14`; its inner edge lies on the sphere of 10, nearer than 16.16:
    ///   the same.
    /// - A hollow of radius 16.5 leaves it from `sqrt(272.25 - 49) = 14.94`, outside the
    ///   contact at 14.57, its edge 16.5 from the middle, further than 16.16: the round runs
    ///   over that edge, and the leg is carried on by 4.
    /// - A round pocket of radius 15 about the axis, from z = 4 up, leaves the flat from 15,
    ///   outside the contact too, its inner edge on a cylinder: by 4.
    #[test]
    fn a_wall_on_a_sphere_is_carried_two_sizes_deep_where_the_round_may_leave_the_flat() {
        session::set_thread_fixes(UpstreamFixes::NAMES.iter().copied()).unwrap();
        let cut = |with: Option<Body>| {
            let ball = crate::make_sphere([0.0; 3], 17.4).unwrap();
            let above = crate::make_box([-20.0, -20.0, 7.0], [40.0, 40.0, 20.0]).unwrap();
            let mut b = crate::boolean::boolean(ball, above, BooleanOp::Subtract)
                .unwrap()
                .unwrap();
            if let Some(tool) = with {
                b = crate::boolean::boolean(b, tool, BooleanOp::Subtract)
                    .unwrap()
                    .unwrap();
            }
            let leg = crate::make_box([10.0, -6.0, -6.0], [20.0, 12.0, 12.0]).unwrap();
            crate::boolean::boolean(b, leg, BooleanOp::Union)
                .unwrap()
                .unwrap()
        };
        let contact = 17.4 - 261.16_f64.sqrt() + 0.5;
        let cases = [
            (None, contact),
            (Some(crate::make_sphere([0.0; 3], 10.0).unwrap()), contact),
            (Some(crate::make_sphere([0.0; 3], 16.5).unwrap()), 4.0),
            (
                Some(make_cylinder([0.0, 0.0, 4.0], 15.0, 10.0).unwrap()),
                4.0,
            ),
        ];
        for (i, (with, expect)) in cases.into_iter().enumerate() {
            let depths = carried_depths(&cut(with));
            assert_eq!(depths.len(), 1, "case {i}: {depths:?}");
            // (the plan takes the flat a tolerance nearer the middle)
            assert!(
                (depths[0] - expect).abs() < 1e-5,
                "case {i}: {depths:?}, expected {expect}"
            );
        }
    }

    /// The same beside a cone of rays from the ball's middle through the flat's rim, in the
    /// flat's place: the middle lies on the cone, so the round's contact is
    /// `sqrt(17.4^2 - 2 x 2 x 17.4) = sqrt(233.16) = 15.27` from it. The cone's face has a seam
    /// along one ray, which is no end of the face.
    ///
    /// - The cone down to its apex has no edge but the rim and the seam:
    ///   `17.4 - sqrt(233.16) + 0.5`.
    /// - A hollow of radius 14.4 about the middle ends the face nearer than 15.27: the same.
    /// - A hollow of radius 16 ends it further than 15.27: by 4.
    #[test]
    fn a_wall_on_a_sphere_beside_a_cone_of_rays_is_carried_by_the_rounds_contact_with_it() {
        session::set_thread_fixes(UpstreamFixes::NAMES.iter().copied()).unwrap();
        let rho = (17.4_f64 * 17.4 - 49.0).sqrt();
        let cut = |hollow: Option<f64>| {
            // the cone from its apex at the middle up to twice the rim's height and radius,
            // turned so that its seam runs up the side of +y
            let cone = crate::make_cone([0.0; 3], 2.0 * rho, 0.0, 14.0).unwrap();
            cone.transform(&[
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 14.0, 1.0],
            ])
            .unwrap();
            let ball = crate::make_sphere([0.0; 3], 17.4).unwrap();
            let above = crate::make_box([-20.0, -20.0, 14.0], [40.0, 40.0, 20.0]).unwrap();
            let mut b = crate::boolean::boolean(ball, above, BooleanOp::Subtract)
                .unwrap()
                .unwrap();
            b = crate::boolean::boolean(b, cone, BooleanOp::Subtract)
                .unwrap()
                .unwrap();
            if let Some(radius) = hollow {
                let tool = crate::make_sphere([0.0; 3], radius).unwrap();
                b = crate::boolean::boolean(b, tool, BooleanOp::Subtract)
                    .unwrap()
                    .unwrap();
            }
            // (the leg starts 14.5 out, where the cone is `7 x 14.5 / rho = 6.37` high, over its
            // top at 6)
            let leg = crate::make_box([14.5, -6.0, -6.0], [16.0, 12.0, 12.0]).unwrap();
            crate::boolean::boolean(b, leg, BooleanOp::Union)
                .unwrap()
                .unwrap()
        };
        let contact = 17.4 - 233.16_f64.sqrt() + 0.5;
        let cases = [(None, contact), (Some(14.4), contact), (Some(16.0), 4.0)];
        for (i, (with, expect)) in cases.into_iter().enumerate() {
            let depths = carried_depths(&cut(with));
            assert_eq!(depths.len(), 1, "case {i}: {depths:?}");
            // (the plan takes the flat a tolerance nearer the middle)
            assert!(
                (depths[0] - expect).abs() < 1e-5,
                "case {i}: {depths:?}, expected {expect}"
            );
        }
    }

    /// The plane the plan gives to part a leg on a ball lengthwise, behind the foot the round
    /// reaches.
    ///
    /// The ball of radius 17.4 is cut flat at z = 7 and the round is of 2. The rolling ball's
    /// centre is at the height 5, 15.4 from the middle, so the line from the middle through
    /// its contact with the sphere is `acos(5 / 15.4) = 71.05` degrees from the z axis. Half a
    /// round further along the sphere is `1 / 17.4` radians: the foot's points within 74.35
    /// degrees of the axis, above `17.4 cos 74.35 = 4.695`, are those the round reaches. A leg
    /// along x has walls whose normals are along y and z, so the walls run along x; the rim is
    /// towards +z, and the plane is z = h with its normal up, half a round (1) and one step
    /// between samples under the lowest sampled point of the foot above 4.695. The foot's
    /// edges are 12.3 long (the arc over a chord of 12 on a circle of radius 16.33) and
    /// sampled in 128 steps for this, the samples from 12 / 128 = 0.094 to 0.1125 apart (a
    /// sixth over the even step, allowed for the edge's own parameter). So h is from
    /// `3.695 - 0.1125` to `3.695 + 0.1125 - 0.094`: 3.5825 to 3.714. Placed from the 16
    /// samples the box is made of, the plane came out up to 0.9 higher, above foot the round
    /// reaches. (An edge the sphere's seam parts in two has steps of half the size, within
    /// the same bounds.)
    ///
    /// - A leg 12 square, from z = -6 to 6: the plane, as above.
    /// - A leg from z = 4.5 to 6: no point of its foot is under such a plane, none.
    /// - The square leg, the flat hollowed by a sphere of 16.5 so that the round may run over
    ///   its inner edge (the test above): where the round goes is not known, none.
    ///
    /// Beside a cone of rays from the middle through the rim, in the flat's place, the ball's
    /// centre is 2 off the cone and 15.4 from the middle, so the contact with the sphere is
    /// `asin(2 / 15.4) = 7.46` degrees from the cone, on the leg's side,
    /// `acos(7 / 17.4) + 7.46 = 73.74` degrees from the axis: the foot is reached above
    /// `17.4 cos(73.74 + 3.29) = 3.905`, and h is from `2.905 - 0.1125` to `2.905 + 0.0185`.
    #[test]
    fn a_wall_on_a_sphere_is_planned_with_a_plane_behind_the_foot_the_round_reaches() {
        session::set_thread_fixes(UpstreamFixes::NAMES.iter().copied()).unwrap();
        let flat = |hollow: Option<f64>, leg: Body| {
            let ball = crate::make_sphere([0.0; 3], 17.4).unwrap();
            let above = crate::make_box([-20.0, -20.0, 7.0], [40.0, 40.0, 20.0]).unwrap();
            let mut b = crate::boolean::boolean(ball, above, BooleanOp::Subtract)
                .unwrap()
                .unwrap();
            if let Some(radius) = hollow {
                let tool = crate::make_sphere([0.0; 3], radius).unwrap();
                b = crate::boolean::boolean(b, tool, BooleanOp::Subtract)
                    .unwrap()
                    .unwrap();
            }
            crate::boolean::boolean(b, leg, BooleanOp::Union)
                .unwrap()
                .unwrap()
        };
        let square = || crate::make_box([10.0, -6.0, -6.0], [20.0, 12.0, 12.0]).unwrap();
        let low = crate::make_box([10.0, -6.0, 4.5], [20.0, 12.0, 1.5]).unwrap();
        let rho = (17.4_f64 * 17.4 - 49.0).sqrt();
        let dish = {
            let cone = crate::make_cone([0.0; 3], 2.0 * rho, 0.0, 14.0).unwrap();
            cone.transform(&[
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 14.0, 1.0],
            ])
            .unwrap();
            let ball = crate::make_sphere([0.0; 3], 17.4).unwrap();
            let above = crate::make_box([-20.0, -20.0, 14.0], [40.0, 40.0, 20.0]).unwrap();
            let b = crate::boolean::boolean(ball, above, BooleanOp::Subtract)
                .unwrap()
                .unwrap();
            let b = crate::boolean::boolean(b, cone, BooleanOp::Subtract)
                .unwrap()
                .unwrap();
            let leg = crate::make_box([14.5, -6.0, -6.0], [16.0, 12.0, 12.0]).unwrap();
            crate::boolean::boolean(b, leg, BooleanOp::Union)
                .unwrap()
                .unwrap()
        };
        let past = 1.0 / 17.4;
        let beside_flat = 17.4 * ((5.0_f64 / 15.4).acos() + past).cos() - 1.0;
        let beside_dish =
            17.4 * ((7.0_f64 / 17.4).acos() + (2.0_f64 / 15.4).asin() + past).cos() - 1.0;
        assert!((beside_flat - 3.695).abs() < 1e-3 && (beside_dish - 2.905).abs() < 1e-3);
        let cases = [
            (flat(None, square()), Some(beside_flat)),
            (flat(None, low), None),
            (flat(Some(16.5), square()), None),
            (dish, Some(beside_dish)),
        ];
        for (i, (b, expect)) in cases.into_iter().enumerate() {
            let walls = sphere_walls(&b);
            assert_eq!(walls.len(), 1, "case {i}");
            match (walls[0].near, expect) {
                (None, None) => {}
                (Some(cut), Some(least)) => {
                    assert!(
                        (cut.normal - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-9,
                        "case {i}: {:?}",
                        cut.normal
                    );
                    // the rectangle lies in the plane z = h
                    for at in cut.corners {
                        assert!(
                            at.z >= least - 0.1125 && at.z <= least + 0.0185,
                            "case {i}: {at:?}, expected about {least}"
                        );
                    }
                }
                (got, _) => panic!("case {i}: {got:?}, expected {expect:?}"),
            }
        }
    }

    /// rev-49 and krev on #34792: the rim round into a boss touching the rim, which main builds
    /// through the boss's closed loop, still builds where the open run's column (the drafted
    /// block's leaning walls, new with T-7242) fails: the build is forced to fail whenever an
    /// open run's column is planned, and the closed loop's columns alone are built, as main
    /// does. The same round with the open run's column built takes the same: the block lies
    /// clear of the round.
    #[test]
    fn a_boss_round_main_builds_still_builds_when_the_open_runs_column_fails() {
        session::set_thread_fixes(UpstreamFixes::NAMES.iter().copied()).unwrap();
        let expect = taken(1.0);
        for fail in [false, true] {
            let b = boss_and_drafted_block();
            let before = b.volume(1e-10).unwrap();
            let e = rim(&b);
            FAIL_OPEN_RUNS.with(|f| f.set(fail));
            FAILED_OPEN_RUNS.with(|n| n.set(0));
            let made = crate::blend::blend(&b, Blend::Round, &[e], &[1.0], &[], Corners::Filled);
            FAIL_OPEN_RUNS.with(|f| f.set(false));
            // the open run's column was planned, and (forced) failed
            if fail {
                assert!(
                    FAILED_OPEN_RUNS.with(std::cell::Cell::get) > 0,
                    "no open run planned"
                );
            }
            made.unwrap_or_else(|err| panic!("fail {fail}: {err:?}"));
            assert!(b.check(CheckLevel::All).unwrap().is_valid(), "fail {fail}");
            assert_eq!(b.solid_count().unwrap(), 1, "fail {fail}");
            let got = before - b.volume(1e-10).unwrap();
            assert!(
                ((got - expect) / expect).abs() < 1e-7,
                "fail {fail}: took {got}, expected {expect}"
            );
        }
    }
}
