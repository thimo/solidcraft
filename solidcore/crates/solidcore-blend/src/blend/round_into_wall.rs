//! (not upstream) The plan of a convex blend whose contact line on a flat face runs off that
//! face across a concave edge into the wall standing on it: for an application that builds the
//! blend as if the wall's solid were not there, then gives back the body's material within the
//! wall carried on through the face (tangency-labs/solidcore#3466, T-6921).
//!
//! A disc's bottom rim rounded where a boss stands on the bottom face near the rim: the bottom
//! face between the rim and the boss's foot is narrower than the round, so the round's contact
//! line on it would lie inside the boss's foot. The executives refuse the round there ("the
//! blend runs off a face into the material"), and where the boss's foot touches the rim, so
//! the face narrows to a point, as a face that "no blend of any size fits". The round users
//! draw is the round of the disc, kept at its radius, cut off by the boss's wall carried on up
//! into the disc: the boss stays whole, and the round dies out where the wall meets the rim.
//!
//! [`plan`] finds where that applies and measures it. For each flat face beside a picked edge,
//! the concave edges of that face that are not picked and whose other face (the wall) is ruled
//! square to the face (a plane square to it, a cylinder about an axis square to it, or a
//! surface of extrusion along its normal) and which close up into loops are the feet of walls
//! the blend can run into; a loop within the blend's reach of a picked edge is planned as a
//! [`WallColumn`]: the loop's pieces in the face's plane, oriented end to end, and how far the
//! column reaches either side of the face. The application then:
//!
//! 1. sweeps each loop along the face's normal into the walls' side, past the body (the
//!    walls' column below the face), and cuts it from the body: the walls' solid is gone and
//!    the face runs on across their feet;
//! 2. blends the picked edges on that body, as asked;
//! 3. sweeps each loop through the face from below the body to [`WallColumn::above`] into the
//!    face's material (the whole column), and joins the body's material within it back on.
//!
//! The material within a column is then the body's, untouched; outside every column it is the
//! blend on the body without the walls. So the blend keeps its radius and stops on each wall
//! carried on through the face, the trim a blend that overflows a face gets
//! ([`crate::blend::fillet_overflow`]), here across a concave edge.
//!
//! A wall standing on a sphere (a ball with a leg, the rim of its flat or of a dish turned about
//! the ball's middle rounded beside the leg) has no
//! one direction to sweep its foot along, so [`plan_on_spheres`] plans it apart, as a
//! [`SphereWall`]: a box round the wall's foot, and how far the wall is carried on into the ball.
//! The application takes the part within the box less the ball as the wall's solid, moves that
//! solid's faces on the sphere inwards (an offset, which extends the walls), and goes on as
//! above. [`sphere_faces`] and [`on_feet`] tell it that the solid it has is the wall's alone.
//! A wall that leans may, far from the rim, never reach that deep under the sphere, and its
//! solid is then not carried on whole. The round takes material off only near the rim, so the
//! plan also gives a plane along the walls behind the foot the round reaches
//! ([`SphereWall::near`]): the application carries on the part of the solid on the rim's side
//! of it alone, and sees in its result that the round ended there ([`on_near_cut_face`]) and
//! took nothing behind the plane. The plane is given only where every wall runs along one
//! line, which it holds ([`walls_run`]): such walls, carried on, stay on their own side of it.
//!
//! | Rust          | What                                                                 |
//! |---------------|----------------------------------------------------------------------|
//! | [`plan`]      | each wall loop a picked edge's blend can run into, as a column       |
//! | [`WallColumn`] | the loop's pieces and the column's reach either side of the face    |
//! | [`WallPiece`] | one piece of a loop: a line, a circular arc, or an edge's own NURBS  |
//! | [`plan_on_spheres`] | each wall loop on a sphere a picked edge's round can run into  |
//! | [`SphereWall`] | the box round the loop and how far the wall is carried on           |
//! | [`sphere_faces`] | the faces of the wall's solid on the sphere, and their outline    |
//! | [`on_feet`]   | whether points of that outline lie on the loop                       |
//! | [`NearCut`]   | the plane that parts off the foot the round reaches, as a half space |
//! | [`on_near_cut_face`] | whether a face of the result lies on a wall's parting plane   |

use crate::blend::fill_past_rim::{exact_implicit_of, exact_ruling, Ruling, SQUARE};
use crate::blend::fillet_overflow::outward_plane;
use crate::blend::fillet_solver::p5::is_concave_edge;
use crate::error::{Result, SolidError};
use crate::kernel::Kernel;
use crate::math::{det, Point3, Vec3};
use crate::nurbs::b_spline_surface::p1::BSplineSurface;
use crate::query::api_queries::{brep_bounding_box, edge_closest_point, face_normal_at_edge};
use crate::surface::implicit::Implicit;
use crate::surface::surface::SurfaceKind;
use crate::topology::face::p4 as face4;
use crate::topology::{edge, vertex, Brep, EdgeId, FaceId, VertexId};

const OP: &str = "blend::round_into_wall";

/// How far past a picked edge, in blend sizes, a wall's foot can be for the blend to run into
/// it: the contact line on the face lies the size times the cotangent of half the edge's angle
/// from the edge, at most twice the size for an edge of 53 degrees or more; three sizes take
/// sharper edges too. A loop past it is not planned (its column would give back nothing the
/// blend takes).
pub const REACH: f64 = 3.0;

/// How far the column reaches into the face's material, in blend sizes: past the contact line
/// on the picked edge's other face for an edge of 37 degrees or more (`cot(18.5 deg) = 3`).
pub const ABOVE: f64 = 3.0;

/// Samples along each piece of a loop for the distance to a picked edge (a filter only: a loop
/// planned that the blend does not reach gives back nothing).
const SAMPLES: u32 = 16;

/// One piece of a wall loop in the face's plane, oriented along the loop.
#[derive(Debug, Clone, PartialEq)]
pub enum WallPiece {
    /// The line from `a` to `b` (the foot of a planar wall).
    Line {
        /// Its start.
        a: Point3,
        /// Its end.
        b: Point3,
    },
    /// The arc about `center`, counter-clockwise about the unit `axis` from the unit
    /// `reference` through `sweep` radians (0 < `sweep` <= 2 pi): the foot of a cylinder wall.
    Arc {
        /// The centre, in the face's plane.
        center: Point3,
        /// The axis (along or against the face's normal).
        axis: Vec3,
        /// The direction of the arc's start from the centre.
        reference: Vec3,
        /// The radius.
        radius: f64,
        /// The sweep, radians.
        sweep: f64,
    },
    /// A NURBS curve: the foot of a wall that is a surface of extrusion along the face's
    /// normal, the edge's own curve over its interval (run backwards where the loop does).
    Nurbs {
        /// The degree.
        degree: usize,
        /// The control points, Cartesian, with their weights.
        points: Vec<[f64; 4]>,
        /// The clamped knot vector (points + degree + 1 knots).
        knots: Vec<f64>,
    },
}

/// A wall loop the blend runs into, as the column the application sweeps from it.
#[derive(Debug, Clone, PartialEq)]
pub struct WallColumn {
    /// The flat face the walls stand on.
    pub face: FaceId,
    /// The loop's pieces moved to [`Self::above`] against [`Self::up`] (into the face's
    /// material), each one's end the next one's start, the last's the first's: the start of the
    /// column swept from there along [`Self::up`] to the face.
    pub pieces: Vec<WallPiece>,
    /// The face's outward normal: from the face towards the walls (unit).
    pub up: Vec3,
    /// How far along [`Self::up`] from the face the box below reaches: past the body.
    pub below: f64,
    /// How far against [`Self::up`] (into the face's material) the column reaches.
    pub above: f64,
    /// The box below's outline in the face's plane, a rectangle around the loop grown by the
    /// blend's size, corner to corner.
    pub box_corners: [Point3; 4],
    /// A point of the loop, for messages.
    pub at: Point3,
    /// How near an edge of the part without the walls is to a picked edge's middle point to be
    /// that edge found again: the larger of the body's tolerance and a millionth of the size.
    pub tolerance: f64,
    /// Not the fork's (T-7366): the walls stand outside the loop, as a cavity's round its
    /// floor, and not inside it, as a boss's: the loop is the face's outline, and the picked
    /// edges lie within it. The box below then reaches over the whole body
    /// ([`Self::box_corners`]), and the column is the body's material outside the loop.
    pub outside: bool,
    /// Not the fork's (T-7242): an open run of feet of walls that are planes, at any slope
    /// (an overhang leaning over the face, a wall whose feet close no loop). Each wall is
    /// carried on through the face along its own slope, as the half-space on its material side
    /// of its plane. The column is the slab below the face within [`Self::box_corners`], cut to
    /// all the run's half-spaces together (the walls of one solid). Empty for a loop.
    pub half_spaces: Vec<HalfSpace>,
    /// How [`Self::half_spaces`] make the walls' material: `true` where it is their common
    /// part (the walls bound a convex piece of material, an overhang with its end), `false`
    /// where it is their union (the run wraps round a gap in the material, a window's sides).
    pub convex: bool,
}

/// How far from square to the face a wall's slope must be to lean over it (one minus the
/// cosine of the angle between the slope and the face's inward normal): about 0.08 degrees.
pub const LEANS: f64 = 1e-6;

impl WallColumn {
    /// Whether a wall of the column leans over its face: a half-space whose slope is more than
    /// [`LEANS`] off square to the face. A column of walls all square to the face (a boss, a
    /// cavity's sides) does not.
    pub fn leans(&self) -> bool {
        self.half_spaces
            .iter()
            .any(|h| -h.slope.dot(self.up) < 1.0 - LEANS)
    }
}

/// One planar wall of an open run carried on through the face ([`WallColumn::half_spaces`]): a
/// rectangle square to [`Self::slope`], one side along the wall's foot (extended well past its
/// ends) and the rest on the wall's material side, swept along the slope by [`Self::length`]
/// from above the face to below the column. Its side through the foot lies in the wall's plane.
#[derive(Debug, Clone, PartialEq)]
pub struct HalfSpace {
    /// The rectangle's sides, end to end.
    pub pieces: Vec<WallPiece>,
    /// In the wall's plane, square to its foot, down through the face (unit).
    pub slope: Vec3,
    /// How far the rectangle is swept along [`Self::slope`].
    pub length: f64,
}

/// How a wall stands on the face: its foot a line, an arc of the cylinder about `axis`, or a
/// curve of a surface of extrusion.
#[derive(Debug, Clone, Copy)]
enum Wall {
    Plane,
    Cylinder {
        origin: Point3,
        axis: Vec3,
        radius: f64,
    },
    Extrusion,
}

fn invalid(why: &'static str) -> SolidError {
    SolidError::invalid_input(OP, why)
}

/// How face `w` stands on a face of outward normal `up`, where it is ruled along `up`:
/// a plane holding `up`, a cylinder about an axis along `up` (both read exactly), or a surface
/// of extrusion whose extrusion vector is along `up`. `None` otherwise.
fn wall_of(k: &Kernel, b: &Brep, w: FaceId, up: Vec3) -> Result<Option<Wall>> {
    match exact_ruling(k, b, w)? {
        Some(r @ Ruling::Plane { .. }) => return Ok(r.holds(up).then_some(Wall::Plane)),
        Some(
            r @ Ruling::Axis {
                origin,
                axis,
                radius,
            },
        ) => {
            return Ok(r.holds(up).then_some(Wall::Cylinder {
                origin,
                axis,
                radius,
            }));
        }
        None => {}
    }
    let Some(surface) = crate::topology::face::p2::surface(b, w)? else {
        return Ok(None);
    };
    match surface.kind() {
        SurfaceKind::SurfOfExtrusion(x) => {
            let v = x.extrusion_vector();
            let len = v.length();
            if len > 0.0 && len.is_finite() && (v / len).cross(up).length() <= SQUARE {
                return Ok(Some(Wall::Extrusion));
            }
        }
        SurfaceKind::BSpline(s) if net_is_extrusion(s, up)? => {
            return Ok(Some(Wall::Extrusion));
        }
        _ => {}
    }
    Ok(None)
}

/// Whether the B-spline surface `s` is an extrusion along `up`, read from its net: in one
/// direction it is of degree 1 with two rows of points, each point of the second row the
/// matching point of the first moved by one vector along `up` (to the rounding of the points,
/// relative to the net's size), with the same weight. Every ruling of the surface is then that
/// vector's line, exactly as the net holds it.
fn net_is_extrusion(s: &BSplineSurface, up: Vec3) -> Result<bool> {
    use crate::nurbs::b_spline_surface::p1::SurfParamType;
    use crate::nurbs::math::NOW;
    let (nu, nv, points) = s.control_points()?;
    let at = |i: usize, j: usize| points.get(i * nv + j).copied();
    let cart = |p: crate::nurbs::math::CPoint| {
        let w = if p.w == NOW { 1.0 } else { p.w };
        (Point3::new(p.x / w, p.y / w, p.z / w), p.w)
    };
    let size = points
        .iter()
        .map(|p| (cart(*p).0 - Point3::ZERO).length())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let tol = 1e-12 * size * 16.0;
    // the pairs of points across the degree-1 direction
    let pairs: Vec<(usize, usize, usize, usize)> = if s.degree(SurfParamType::U) == 1 && nu == 2 {
        (0..nv).map(|j| (0, j, 1, j)).collect()
    } else if s.degree(SurfParamType::V) == 1 && nv == 2 {
        (0..nu).map(|i| (i, 0, i, 1)).collect()
    } else {
        return Ok(false);
    };
    let mut shift: Option<Vec3> = None;
    for (i0, j0, i1, j1) in pairs {
        let (Some(a), Some(b)) = (at(i0, j0), at(i1, j1)) else {
            return Ok(false);
        };
        let ((pa, wa), (pb, wb)) = (cart(a), cart(b));
        if (wa - wb).abs() > tol.max(1e-14 * wa.abs()) {
            return Ok(false);
        }
        let d = pb - pa;
        match shift {
            None => shift = Some(d),
            Some(first) if (d - first).length() > tol => return Ok(false),
            Some(_) => {}
        }
    }
    let Some(d) = shift else {
        return Ok(false);
    };
    let len = d.length();
    Ok(len > tol && (d / len).cross(up).length() <= SQUARE.max(tol / len))
}

/// The edge's curve at the fraction `s` of its interval.
fn edge_point(k: &Kernel, b: &Brep, e: EdgeId, s: f64) -> Result<Point3> {
    let ivl = b.edge(e)?.interval;
    let curve = edge::curve(b, e)?.ok_or_else(|| invalid("a wall's foot without a curve"))?;
    curve.evaluate_point(k, ivl.evaluate(s))
}

/// The piece of the loop along edge `e`, entered at `from` (its start vertex, else its end:
/// `reversed`), on a wall of kind `wall`.
fn piece(
    k: &Kernel,
    b: &Brep,
    e: EdgeId,
    reversed: bool,
    wall: Wall,
    up: Vec3,
) -> Result<Option<WallPiece>> {
    let (s, t) = if reversed { (1.0, 0.0) } else { (0.0, 1.0) };
    let a = edge_point(k, b, e, s)?;
    let z = edge_point(k, b, e, t)?;
    Ok(match wall {
        Wall::Plane => Some(WallPiece::Line { a, b: z }),
        Wall::Extrusion => nurbs_of(k, b, e, reversed)?,
        Wall::Cylinder {
            origin,
            axis,
            radius,
        } => {
            let center = origin + axis * (a - origin).dot(axis);
            let Ok(reference) = (a - center).unitize() else {
                return Ok(None);
            };
            let mid = edge_point(k, b, e, 0.5)?;
            let closed = edge::is_closed(b, e)?;
            let angle = |n: Vec3, p: Point3| {
                let side = n.cross(reference);
                let v = p - center;
                let a = det::atan2(v.dot(side), v.dot(reference));
                if a < 0.0 {
                    a + std::f64::consts::TAU
                } else {
                    a
                }
            };
            let mut found = None;
            for n in [up, -up] {
                let m = angle(n, mid);
                let sweep = if closed {
                    std::f64::consts::TAU
                } else {
                    angle(n, z)
                };
                if sweep > 0.0 && m < sweep {
                    found = Some(WallPiece::Arc {
                        center,
                        axis: n,
                        reference,
                        radius,
                        sweep,
                    });
                    break;
                }
            }
            found
        }
    })
}

/// A loop of wall feet: each edge, with whether the loop runs it from its end to its start.
type Loop = Vec<(EdgeId, bool)>;

/// The edge's curve over its interval as NURBS data, run backwards where `reversed` (its points
/// in reverse order, its knots mirrored in their span); `None` for a curve with no clamped
/// B-spline form.
fn nurbs_of(k: &Kernel, b: &Brep, e: EdgeId, reversed: bool) -> Result<Option<WallPiece>> {
    let Some(c) = edge::create_trimmed_nurbs_curve(k, b, e)? else {
        return Ok(None);
    };
    let Some(bs) = crate::blend::fillet_corner::p1::nurbs_curve(&c).ok() else {
        return Ok(None);
    };
    let can = bs.canonical()?;
    let degree = can.degree;
    let mut knots = Vec::new();
    for (&u, &m) in can.knots.iter().zip(&can.knot_multiplicities) {
        knots.extend(std::iter::repeat_n(u, m));
    }
    let clamped = can.knot_multiplicities.first().is_some_and(|&m| m > degree)
        && can.knot_multiplicities.last().is_some_and(|&m| m > degree);
    if !clamped || knots.len() != can.control_points.len() + degree + 1 {
        return Ok(None);
    }
    let mut points: Vec<[f64; 4]> = can
        .control_points
        .iter()
        .enumerate()
        .map(|(i, p)| [p.x, p.y, p.z, can.weights.get(i).copied().unwrap_or(1.0)])
        .collect();
    if reversed {
        points.reverse();
        let (lo, hi) = (
            knots.first().copied().unwrap_or(0.0),
            knots.last().copied().unwrap_or(0.0),
        );
        knots = knots.iter().rev().map(|u| lo + hi - u).collect();
    }
    Ok(Some(WallPiece::Nurbs {
        degree,
        points,
        knots,
    }))
}

/// `piece` moved by `by`.
fn moved(piece: WallPiece, by: Vec3) -> WallPiece {
    match piece {
        WallPiece::Line { a, b } => WallPiece::Line {
            a: a + by,
            b: b + by,
        },
        WallPiece::Arc {
            center,
            axis,
            reference,
            radius,
            sweep,
        } => WallPiece::Arc {
            center: center + by,
            axis,
            reference,
            radius,
            sweep,
        },
        WallPiece::Nurbs {
            degree,
            points,
            knots,
        } => WallPiece::Nurbs {
            degree,
            points: points
                .into_iter()
                .map(|p| [p[0] + by.x, p[1] + by.y, p[2] + by.z, p[3]])
                .collect(),
            knots,
        },
    }
}

/// The rectangle in the plane through `o` square to `up` around `pieces` (a NURBS piece within
/// its control points' box, an arc within its circle's), grown by `grow`, corner to corner.
fn box_around(pieces: &[WallPiece], o: Point3, up: Vec3, grow: f64) -> Option<[Point3; 4]> {
    let seed = if up.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let x = (seed - up * seed.dot(up)).unitize().ok()?;
    let y = up.cross(x);
    let (mut lx, mut ly, mut hx, mut hy) = (
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    );
    let mut take = |p: Point3, r: f64| {
        let (u, v) = ((p - o).dot(x), (p - o).dot(y));
        lx = lx.min(u - r);
        hx = hx.max(u + r);
        ly = ly.min(v - r);
        hy = hy.max(v + r);
    };
    for piece in pieces {
        match piece {
            WallPiece::Line { a, b } => {
                take(*a, 0.0);
                take(*b, 0.0);
            }
            WallPiece::Arc { center, radius, .. } => take(*center, *radius),
            WallPiece::Nurbs { points, .. } => {
                for p in points {
                    take(Point3::new(p[0], p[1], p[2]), 0.0);
                }
            }
        }
    }
    if ![lx, ly, hx, hy].iter().all(|t| t.is_finite()) {
        return None;
    }
    let at = |u: f64, v: f64| o + x * u + y * v;
    Some([
        at(lx - grow, ly - grow),
        at(hx + grow, ly - grow),
        at(hx + grow, hy + grow),
        at(lx - grow, hy + grow),
    ])
}

/// The points of a picked edge [`encloses`] chooses from.
const EDGE_SAMPLES: u32 = 7;

/// Not the fork's (T-7366): whether the loop `chain` (its edges, each run as `chain` orients
/// it), seen along `up` in the plane through `o`, winds round the point of `points` farthest
/// from it (a picked edge's points: one on the loop, where the edge touches it, decides
/// nothing): the polygon through [`SAMPLES`] points of each edge, by its winding number.
fn encloses(
    k: &Kernel,
    b: &Brep,
    chain: &[(EdgeId, bool)],
    points: &[Point3],
    o: Point3,
    up: Vec3,
) -> Result<bool> {
    let seed = if up.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let Ok(x) = (seed - up * seed.dot(up)).unitize() else {
        return Ok(false);
    };
    let y = up.cross(x);
    let flat = |q: Point3| ((q - o).dot(x), (q - o).dot(y));
    let mut ring = Vec::new();
    for &(g, reversed) in chain {
        for i in 0..SAMPLES {
            let s = f64::from(i) / f64::from(SAMPLES);
            ring.push(flat(edge_point(
                k,
                b,
                g,
                if reversed { 1.0 - s } else { s },
            )?));
        }
    }
    let gap = |q: Point3| {
        let (qx, qy) = flat(q);
        ring.iter()
            .map(|&(rx, ry)| (rx - qx) * (rx - qx) + (ry - qy) * (ry - qy))
            .fold(f64::INFINITY, f64::min)
    };
    let Some(&p) = points.iter().max_by(|a, b| gap(**a).total_cmp(&gap(**b))) else {
        return Ok(false);
    };
    let (px, py) = flat(p);
    let mut winding = 0_i32;
    for (&(ax, ay), &(bx, by)) in ring.iter().zip(ring.iter().cycle().skip(1)) {
        let side = (bx - ax) * (py - ay) - (px - ax) * (by - ay);
        if ay <= py && by > py && side > 0.0 {
            winding += 1;
        } else if ay > py && by <= py && side < 0.0 {
            winding -= 1;
        }
    }
    Ok(winding != 0)
}

/// The edge's start and end vertices (both, else none).
fn ends(b: &Brep, e: EdgeId) -> Result<Option<[VertexId; 2]>> {
    Ok(match edge::start_end_vertices(b, e)? {
        (Some(s), Some(t)) => Some([s, t]),
        _ => None,
    })
}

/// The loops the edges `feet` close into, each as its edges with whether each is run end to
/// start: `None` where they do not close into loops one way only (a vertex where three or more
/// of them meet, or a chain left open).
fn loops(b: &Brep, feet: &[EdgeId]) -> Result<Option<Vec<Loop>>> {
    let mut used = vec![false; feet.len()];
    let mut out = Vec::new();
    for start in 0..feet.len() {
        if used.get(start).copied().unwrap_or(true) {
            continue;
        }
        let Some(&e0) = feet.get(start) else {
            return Ok(None);
        };
        let Some([v0, mut at]) = ends(b, e0)? else {
            return Ok(None);
        };
        if let Some(u) = used.get_mut(start) {
            *u = true;
        }
        let mut chain = vec![(e0, false)];
        // each step takes one edge: at most one per edge
        let mut steps = 0;
        while at != v0 {
            steps += 1;
            if steps > feet.len() {
                return Ok(None);
            }
            let mut next = None;
            for (i, &e) in feet.iter().enumerate() {
                if used.get(i).copied().unwrap_or(true) {
                    continue;
                }
                let Some([s, t]) = ends(b, e)? else {
                    return Ok(None);
                };
                let step = if s == at {
                    Some((e, false, t))
                } else if t == at {
                    Some((e, true, s))
                } else {
                    None
                };
                if let Some(step) = step {
                    if next.is_some() {
                        return Ok(None);
                    }
                    next = Some((i, step));
                }
            }
            let Some((i, (e, reversed, onto))) = next else {
                return Ok(None);
            };
            if let Some(u) = used.get_mut(i) {
                *u = true;
            }
            chain.push((e, reversed));
            at = onto;
        }
        out.push(chain);
    }
    Ok(Some(out))
}

/// Not the fork's (T-7242): a wall's foot on the face, and the planar wall standing on it.
type Foot = (EdgeId, FaceId);

/// Not the fork's (T-7242): the open runs `feet` (each a foot and its planar wall) grouped
/// into runs joined end to end at their vertices.
fn runs(b: &Brep, feet: &[Foot]) -> Result<Vec<Vec<Foot>>> {
    let mut groups: Vec<(Vec<VertexId>, Vec<Foot>)> = Vec::new();
    for &(g, w) in feet {
        let ends = ends(b, g)?.map_or_else(Vec::new, |e| e.to_vec());
        // the groups sharing an end with this foot are merged into its group, in their order
        let (joined, mut kept): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .partition(|(vs, _)| ends.iter().any(|v| vs.contains(v)));
        let mut merged = (ends, vec![(g, w)]);
        for (vs, es) in joined.into_iter().rev() {
            merged.0.extend(vs);
            merged.1.extend(es);
        }
        kept.push(merged);
        groups = kept;
    }
    Ok(groups.into_iter().map(|(_, es)| es).collect())
}

/// Not the fork's (T-7242): the column of an open run of planar walls standing on face `f`
/// (outward normal `up`) at any slope, each carried on through `f` along its own slope: a
/// [`WallColumn`] with [`WallColumn::half_spaces`]. The box cut above the face goes round the
/// feet and far enough into the walls' side for the blend. `None` where no foot is within
/// [`REACH`] sizes of a picked edge of `f`, a foot is not straight, or a wall lies along `f`
/// (no slope through it).
#[allow(clippy::too_many_arguments)]
fn half_space_column(
    k: &Kernel,
    b: &mut Brep,
    f: FaceId,
    up: Vec3,
    run: &[Foot],
    picked: &[EdgeId],
    size: f64,
    below: f64,
) -> Result<Option<WallColumn>> {
    let width = 2.0 * (REACH + ABOVE) * size;
    // each foot: its ends, direction, the slope and the wall's material side
    let mut walls = Vec::new();
    let mut near = f64::INFINITY;
    let mut outline = Vec::new();
    for &(g, w) in run {
        let Ok((_, out)) = outward_plane(k, b, w) else {
            return Ok(None);
        };
        let a = edge_point(k, b, g, 0.0)?;
        let z = edge_point(k, b, g, 1.0)?;
        let Ok(d) = (z - a).unitize() else {
            return Ok(None);
        };
        // straight: the foot's middle on the chord (a plane's foot on a plane is a line)
        let mid = edge_point(k, b, g, 0.5)?;
        let chord = (z - a).length();
        if ((mid - a) - d * (mid - a).dot(d)).length() > 1e-9 * chord.max(1.0) {
            return Ok(None);
        }
        for i in 0..=SAMPLES {
            let p = edge_point(k, b, g, f64::from(i) / f64::from(SAMPLES))?;
            for &q in picked {
                if edge::faces(b, q, None)?.contains(&f) {
                    near = near.min(edge_closest_point(k, b, q, p)?.closest.distance);
                }
            }
        }
        // the slope: in the wall's plane, square to the foot, down through the face
        let Ok(mut s) = out.cross(d).unitize() else {
            return Ok(None);
        };
        if s.dot(up) > 0.0 {
            s = -s;
        }
        let through = -s.dot(up);
        if through < 1e-3 {
            return Ok(None);
        }
        // the wall's material lies against its outward normal
        let into = -out;
        outline.push(WallPiece::Line { a, b: z });
        outline.push(WallPiece::Line {
            a: a + into * width,
            b: z + into * width,
        });
        walls.push((a, z, d, s, through, into));
    }
    if near > REACH * size {
        return Ok(None);
    }
    // the walls' material: where every foot lies on the material side of every other wall,
    // their common part; where every foot lies outside every other wall, their union; a run
    // that does both is not planned
    let mut inside = false;
    let mut outside = false;
    for (i, &(a, z, _, _, _, into)) in walls.iter().enumerate() {
        for (j, &(b0, b1, ..)) in walls.iter().enumerate() {
            if i == j {
                continue;
            }
            let mid = b0 + (b1 - b0) * 0.5;
            let side = (mid - a).dot(into);
            let scale = (z - a).length().max((b1 - b0).length()).max(size);
            if side > 1e-9 * scale {
                inside = true;
            } else if side < -1e-9 * scale {
                outside = true;
            }
        }
    }
    if inside && outside {
        return Ok(None);
    }
    let convex = !outside;
    let Some(&(at, ..)) = walls.first() else {
        return Ok(None);
    };
    let Some(box_corners) = box_around(&outline, at, up, size) else {
        return Ok(None);
    };
    // every half-space reaches well past the box, so their common part within the slab is
    // cut by the walls' planes alone
    let reach = box_corners
        .iter()
        .map(|c| (*c - at).length())
        .fold(0.0_f64, f64::max);
    let wide = 4.0 * reach + width;
    let mut half_spaces = Vec::new();
    for (a, z, d, s, through, into) in walls {
        // started back along the slope until every corner is above the face, swept past
        // ABOVE sizes below it for every corner
        let rise = wide * into.dot(up);
        let back = (-rise).max(0.0) / through + size / through;
        let length = back + (ABOVE * size + rise.max(0.0) + size) / through;
        let a0 = a + d * -wide + s * -back;
        let z0 = z + d * wide + s * -back;
        half_spaces.push(HalfSpace {
            pieces: vec![
                WallPiece::Line { a: a0, b: z0 },
                WallPiece::Line {
                    a: z0,
                    b: z0 + into * wide,
                },
                WallPiece::Line {
                    a: z0 + into * wide,
                    b: a0 + into * wide,
                },
                WallPiece::Line {
                    a: a0 + into * wide,
                    b: a0,
                },
            ],
            slope: s,
            length,
        });
    }
    Ok(Some(WallColumn {
        face: f,
        pieces: Vec::new(),
        up,
        below,
        above: ABOVE * size,
        box_corners,
        at,
        tolerance: vertex::corner::xsect_tol_3d_of_brep(k, b).max(1e-6 * size.max(1.0)),
        outside: false,
        half_spaces,
        convex,
    }))
}

/// Each wall loop a blend of `size` on the edges `picked` runs into, as the column the
/// application sweeps from it (the module docs). Empty where there is none.
///
/// # Errors
/// [`SolidError::InvalidInput`] for no edges or a size not finite and positive; the kernel's
/// errors reading the faces, edges and surfaces.
pub fn plan(k: &Kernel, b: &mut Brep, picked: &[EdgeId], size: f64) -> Result<Vec<WallColumn>> {
    if picked.is_empty() || !(size.is_finite() && size > 0.0) {
        return Err(invalid("no edges, or a size not finite and positive"));
    }
    // the body's box, read once the first wall loop is found: a plan that finds none (most
    // calls) costs only the faces' plane tests and their concave edges' wall checks
    let mut corners = None;
    let mut columns: Vec<WallColumn> = Vec::new();
    let mut seen: Vec<FaceId> = Vec::new();
    for &e in picked {
        for f in edge::faces(b, e, None)? {
            if seen.contains(&f) {
                continue;
            }
            seen.push(f);
            let Ok((origin, up)) = outward_plane(k, b, f) else {
                continue;
            };
            // the concave edges of the face not picked whose walls are ruled along its normal;
            // and (T-7242) those whose wall is a plane at any slope, each with that wall
            let mut feet = Vec::new();
            let mut walls = Vec::new();
            let mut planar: Vec<Foot> = Vec::new();
            let mut slanted: Vec<Foot> = Vec::new();
            for g in face4::edges(b, f, None, false, None)? {
                if picked.contains(&g) || !is_concave_edge(k, b, g)? {
                    continue;
                }
                let others: Vec<FaceId> = edge::faces(b, g, None)?
                    .into_iter()
                    .filter(|w| *w != f)
                    .collect();
                let [w] = others.as_slice() else {
                    continue;
                };
                if let Some(wall) = wall_of(k, b, *w, up)? {
                    if matches!(wall, Wall::Plane) {
                        planar.push((g, *w));
                    }
                    feet.push(g);
                    walls.push(wall);
                } else if outward_plane(k, b, *w).is_ok() {
                    slanted.push((g, *w));
                }
            }
            if feet.is_empty() && slanted.is_empty() {
                continue;
            }
            let found = if feet.is_empty() {
                Some(Vec::new())
            } else {
                loops(b, &feet)?
            };
            // feet that close no loop: those on planes are carried on as half-spaces (open
            // runs), the rest are not planned. Only a run with a wall leaning over the face is
            // planned: a run of walls all square to it keeps the executive's answer
            let leaning = slanted.clone();
            let mut open = slanted;
            if found.is_none() {
                open.extend(planar);
            }
            let corners = match corners {
                Some(c) => c,
                None => *corners.insert(brep_bounding_box(k, b, false)?.corners()),
            };
            let below = corners
                .iter()
                .map(|c| (*c - origin).dot(up))
                .fold(0.0_f64, f64::max)
                + size;
            for run in runs(b, &open)? {
                if !run.iter().any(|foot| leaning.contains(foot)) {
                    continue;
                }
                if let Some(column) = half_space_column(k, b, f, up, &run, picked, size, below)? {
                    columns.push(column);
                }
            }
            let Some(found) = found else {
                continue;
            };
            for chain in found {
                // within the blend's reach of a picked edge of this face
                let mut near = f64::INFINITY;
                for &(g, _) in &chain {
                    for i in 0..=SAMPLES {
                        let p = edge_point(k, b, g, f64::from(i) / f64::from(SAMPLES))?;
                        for &q in picked {
                            if edge::faces(b, q, None)?.contains(&f) {
                                near = near.min(edge_closest_point(k, b, q, p)?.closest.distance);
                            }
                        }
                    }
                }
                if near > REACH * size {
                    continue;
                }
                let mut pieces = Vec::new();
                let mut whole = true;
                for &(g, reversed) in &chain {
                    let Some(at) = feet.iter().position(|x| *x == g) else {
                        whole = false;
                        break;
                    };
                    let Some(&wall) = walls.get(at) else {
                        whole = false;
                        break;
                    };
                    let Some(p) = piece(k, b, g, reversed, wall, up)? else {
                        whole = false;
                        break;
                    };
                    pieces.push(p);
                }
                let Some(&(first, _)) = chain.first() else {
                    continue;
                };
                if !whole {
                    continue;
                }
                let at = vertex::point(
                    b,
                    ends(b, first)?.map_or_else(
                        || Err(invalid("a wall's foot without its vertices")),
                        |[s, _]| Ok(s),
                    )?,
                )?;
                // (T-7366) a cavity's walls stand outside its floor's outline: the picked edge
                // lies inside the loop, the walls' solid outside it
                let mut outside = false;
                for &q in picked {
                    if edge::faces(b, q, None)?.contains(&f) {
                        let mut points = Vec::new();
                        for i in 0..EDGE_SAMPLES {
                            let s = (f64::from(i) + 0.5) / f64::from(EDGE_SAMPLES);
                            points.push(edge_point(k, b, q, s)?);
                        }
                        outside |= encloses(k, b, &chain, &points, at, up)?;
                    }
                }
                let around = if outside {
                    // the box below over the whole body
                    corners
                        .iter()
                        .map(|&c| WallPiece::Line { a: c, b: c })
                        .collect()
                } else {
                    pieces.clone()
                };
                let Some(box_corners) = box_around(&around, at, up, size) else {
                    continue;
                };
                let above = ABOVE * size;
                columns.push(WallColumn {
                    face: f,
                    pieces: pieces.into_iter().map(|p| moved(p, up * -above)).collect(),
                    up,
                    below,
                    above,
                    box_corners,
                    at,
                    tolerance: vertex::corner::xsect_tol_3d_of_brep(k, b).max(1e-6 * size.max(1.0)),
                    outside,
                    half_spaces: Vec::new(),
                    convex: true,
                });
            }
        }
    }
    Ok(columns)
}

/// How far under a sphere of radius `radius` a round of `size` on its rim takes material off at
/// most: the depth of the round's contact with the other face, which runs straight from the rim
/// ([`straight_from`]) with the sphere's centre `O` `over` above it (measured against the face's
/// outward normal at the rim: positive where `O` is on the material's side). `None` where no ball
/// of that size touches both.
///
/// The rolling ball of radius `r` touches the sphere of radius `R` from inside, so its centre
/// `c` is `R - r` from `O`. What the round takes off lies between the sphere, the other face up
/// to the ball's contact with it and the ball, and is nowhere deeper than that contact: the
/// distance from `O` has no least value inside that region; a point of the ball's arc at the
/// angle `a` from the sphere's contact, seen from `c`, is
/// `sqrt((R - r)^2 + r^2 + 2 r (R - r) cos a)` from `O`, which falls from the sphere's contact
/// to the other one; and along the other face the depth grows from the edge to the contact.
///
/// That last holds where the other face is a straight line in each plane across the round, the
/// plane through `O`, the ball's centre and its two contacts: a flat face, which that plane cuts
/// along its normal, or a cone or cylinder about an axis through `O`, which it cuts along a
/// ruling. On the line, `d` from `O` at its foot, a point `t` along from the foot is
/// `sqrt(d^2 + t^2)` from `O`. The edge is at `t = T(0)` and the contact at `t = T(r)`, with
/// `T(r) = sqrt((R - r)^2 - h^2)` and `h` the height of `c` over the line: `T` falls as `r`
/// grows, so the contact lies between the foot and the edge.
///
/// With `s = over` the ball's centre is `s - r` above the line (`r` inside the face), so
/// `h = |s - r|`, `d = |s|`, and the contact is `sqrt(s^2 + (R - r)^2 - (s - r)^2) =
/// sqrt(R^2 - 2 r (R - s))` from `O`: its depth under the sphere is
/// `R - sqrt(R^2 - 2 r (R - s))`, never more than `2 r` (a ball that fits has `s >= 2 r - R`).
/// The same `s` holds along the whole rim: a flat face's plane is `s` from `O` everywhere, and
/// the normals of a cone about an axis through `O` all make one angle with that axis.
#[must_use]
pub fn contact_depth(radius: f64, size: f64, over: f64) -> Option<f64> {
    // the ball fits where its centre, `R - r` from `O`, can be `|s - r|` above the line (a NaN
    // fails); then `T^2 >= 0`, and the contact is no further from `O` than the sphere
    if !(size > 0.0 && radius - size >= (over - size).abs()) {
        return None;
    }
    let contact = (radius * radius - 2.0 * size * (radius - over))
        .max(0.0)
        .sqrt();
    Some((radius - contact).max(0.0))
}

/// How far a wall on a sphere is carried on into the ball, in round sizes, where the round is
/// not known to end on the face beside the rim ([`keeps_its_contact`]): it runs over that face's
/// far edge onto whatever lies past it, deeper than [`contact_depth`]. The rolling ball still
/// touches the sphere from inside, so its centre is one size under it and none of its points
/// lies more than two sizes under.
pub const SPHERE_DEPTH: f64 = 2.0;

/// How far below the round's deepest point ([`contact_depth`]) a wall on a sphere is carried on
/// into the ball, in round sizes: the bottom of what is carried lies clear under what the round
/// takes off, and no deeper than that needs. A wall that leans may leave the ball's inside
/// again further down, where it has nothing to be carried onto.
pub const SPHERE_MARGIN: f64 = 0.25;

/// How far past the wall's foot the box of a [`SphereWall`] reaches, in round sizes: its sides
/// lie on no wall near the sphere. The box is sized from points sampled on the feet and is a
/// choice, not a bound on them: where a foot leaves it, a side of the box cuts the sphere's face
/// within the feet, the outline of [`sphere_faces`] has an edge off the feet, [`on_feet`] says
/// so and the wall is not carried on.
const SPHERE_BOX: f64 = 2.0;

/// How far past the round's contact with the sphere, in round sizes along the sphere, a point of
/// a wall's foot is taken as one the round reaches, for the cut of [`SphereWall::near`]. A
/// choice, as [`SPHERE_BOX`]: the application sees whether the round ended on the near side.
pub const SPHERE_PAST: f64 = 0.5;

/// How far behind the hindmost point of the foot the round reaches ([`SPHERE_PAST`]) the cut of
/// [`SphereWall::near`] stands, in round sizes: clear of the round. A choice too.
pub const SPHERE_BEHIND: f64 = 0.5;

/// How far two rims' cones ([`contact_rays`]) may differ, in the axes' cosine and in the half
/// angles, to be one cone: the rims are then pieces of one circle.
const SAME_RAYS: f64 = 1e-9;

/// The most the sine between a face's normal and the cut's may be for the face to lie on the cut
/// ([`on_near_cut_face`]).
const SAME_PLANE: f64 = 1e-6;

/// The least length of the cross product of two walls' unit normals for the walls to have a
/// direction they run along ([`walls_run`]): nearer to parallel, the walls are as one wall.
const RUN_APART: f64 = 0.1;

/// The most a wall's unit normal may have along the direction the walls run along
/// ([`walls_run`]): the sine of 15 degrees. A wall further from that line is not along the
/// others, and its solid carried on would not keep to one side of a plane along them.
const RUN_SQUARE: f64 = 0.258_819_045_102_520_74;

/// Steps of the power iteration in [`walls_run`]. A choice: the direction it gives is tested
/// against every normal, whatever the steps left of it.
const RUN_STEPS: u32 = 64;

/// How many samples of a foot's edge the cut of [`SphereWall::near`] is placed from, for each
/// one of [`SAMPLES`].
const NEAR_FINER: u32 = 8;

/// A wall standing on a sphere beside a picked edge, for the application to carry on into the
/// ball (the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct SphereWall {
    /// The spherical face the wall stands on.
    pub face: FaceId,
    /// The sphere's centre.
    pub center: Point3,
    /// The sphere's radius.
    pub radius: f64,
    /// The closed loop of concave edges of [`Self::face`] the wall stands on.
    pub feet: Vec<EdgeId>,
    /// The bottom of the box round the feet, a rectangle square to [`Self::up`].
    pub box_corners: [Point3; 4],
    /// From the sphere's centre through the middle of the feet (unit).
    pub up: Vec3,
    /// The box's height along [`Self::up`]: past the sphere's top within the loop.
    pub height: f64,
    /// The move of the wall's faces on the sphere along their outward normals, which point into
    /// the ball: the round's deepest point under the sphere ([`contact_depth`]) and
    /// [`SPHERE_MARGIN`] sizes more, or [`SPHERE_DEPTH`] sizes where the round may run on past
    /// the face beside its rim.
    pub depth: f64,
    /// How near a point is to an edge to lie on it, as [`WallColumn::tolerance`].
    pub tolerance: f64,
    /// A plane ([`NearCut`]) that parts the wall's solid lengthwise: on its
    /// normal's side, the part with the foot the round reaches, which can be carried on alone
    /// where the whole cannot (a wall that leans far from the rim may never reach
    /// [`Self::depth`] under the sphere). It holds the direction the walls run along
    /// ([`walls_run`]), so it crosses them along their length, and stands [`SPHERE_BEHIND`]
    /// sizes behind the foot's points within the round's cone of rays ([`contact_rays`]) opened
    /// by [`SPHERE_PAST`] sizes, and one step between the samples it is placed from further
    /// (the foot is sampled [`NEAR_FINER`] times finer for it). A choice, from samples of the
    /// foot: that the round ends on the
    /// near part is the application's to see, in what it builds. The rest of the wall stays on
    /// the part, and a round that reaches its foot is refused as running into it; a round that
    /// reaches past the plane under the sphere, within the wall carried on, leaves the near
    /// part's cut face bare there ([`on_near_cut_face`]). The application also sees that the
    /// round takes nothing behind the plane ([`NearCut::behind`]): walls that run along the
    /// line the plane holds stay, carried on, on their own side of it, so nothing the round
    /// takes lies within the rest of the wall carried on. `None` where the round's place is not known, the walls have no one direction,
    /// or the plane would take nothing off the foot.
    pub near: Option<NearCut>,
}

/// The plane of [`SphereWall::near`], as the half of space on its near side for the application
/// to cut with: a rectangle in the plane swept along its normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearCut {
    /// The rectangle in the plane, about the foot of the wall's middle on it, reaching past
    /// the wall's box on every side.
    pub corners: [Point3; 4],
    /// The plane's unit normal, to the side of the foot the round reaches.
    pub normal: Vec3,
    /// How far to sweep the rectangle along the normal: past the wall's box.
    pub reach: f64,
    /// Where the rest of the wall, carried on, can lie under the sphere: a rectangle square
    /// to the line the walls run along, to sweep along [`Self::along`] by
    /// [`Self::length`]. Across that line it spans the wall's box behind the plane; along
    /// it, from the box's outer end as far in as a line along the walls, from a point of
    /// the rest's foot, goes deeper under the sphere, down to [`SphereWall::depth`]. That
    /// is what the rest carried on is taken to be: a wall that passes the sphere of
    /// `R - depth` by is carried on to where it is deepest and no further, not on through
    /// the ball to its other side. Walls swept along the line hold their solid, carried on
    /// so, within this. (From samples of the foot, one step between them allowed for.)
    pub behind: [Point3; 4],
    /// The unit direction the walls run along ([`walls_run`]), into the ball.
    pub along: Vec3,
    /// How far to sweep [`Self::behind`] along [`Self::along`].
    pub length: f64,
}

impl SphereWall {
    /// Whether `p` lies on [`Self::near`]'s plane, within [`Self::tolerance`].
    #[must_use]
    pub fn on_near_cut(&self, p: Point3) -> bool {
        self.near.is_some_and(|cut| {
            let [at, ..] = cut.corners;
            (p - at).dot(cut.normal).abs() <= self.tolerance
        })
    }
}

/// The direction walls with the unit outward `normals` run along: the unit vector `d` for
/// which the sum of `(n . d)^2` over the normals is least, where every normal is within
/// [`RUN_SQUARE`] of square to it. `None` where no two normals are [`RUN_APART`] from parallel,
/// or a normal is further from square: the walls have no one direction. For walls swept along
/// one line it is that line, and for walls that lean about it by the same angle, all round,
/// the line they lean about.
///
/// That `d` is the eigenvector of the smallest eigenvalue of `M`, the sum of `n n^T`. `M` is
/// symmetric, and its adjugate (the rows `r1 x r2`, `r2 x r0`, `r0 x r1` of `M`'s rows) has
/// the same eigenvectors with the products of the other two eigenvalues: its largest belongs
/// to `M`'s smallest. So `d` is where the power iteration with the adjugate goes, from the
/// adjugate's longest row (the first of equals). For walls swept along one line `M` has the
/// eigenvalue 0, the adjugate is `d d^T` times a number and the start is `d` already. The
/// test against every normal is what makes the answer hold: a start or a step count that left
/// `d` short of the eigenvector gives a direction that is within the angle all the same, or
/// none.
fn walls_run(normals: &[Vec3]) -> Option<Vec3> {
    let apart = normals.iter().enumerate().any(|(i, a)| {
        normals
            .iter()
            .skip(i + 1)
            .any(|c| a.cross(*c).length() >= RUN_APART)
    });
    if !apart {
        return None;
    }
    let zero = Vec3::new(0.0, 0.0, 0.0);
    let rows = normals.iter().fold([zero; 3], |[x, y, z], n| {
        [x + *n * n.x, y + *n * n.y, z + *n * n.z]
    });
    let [r0, r1, r2] = rows;
    let adjugate = [r1.cross(r2), r2.cross(r0), r0.cross(r1)];
    let mut d = adjugate
        .iter()
        .fold(zero, |d, a| if a.length() > d.length() { *a } else { d })
        .unitize()
        .ok()?;
    for _ in 0..RUN_STEPS {
        let [a0, a1, a2] = adjugate;
        d = Vec3::new(a0.dot(d), a1.dot(d), a2.dot(d)).unitize().ok()?;
    }
    normals
        .iter()
        .all(|n| n.dot(d).abs() <= RUN_SQUARE)
        .then_some(d)
}

/// The sphere face `f` lies on exactly, its centre and radius, where the material beside the
/// face's edge `e` lies inside it; `None` for another surface or a hollow.
fn ball_of(k: &Kernel, b: &mut Brep, f: FaceId, e: EdgeId) -> Result<Option<(Point3, f64)>> {
    let Some(Implicit::Sphere { centre, radius }) = exact_implicit_of(k, b, f)? else {
        return Ok(None);
    };
    let Some(outer) = crate::topology::face::p2::outer_faceuse(b, f)? else {
        return Ok(None);
    };
    let out = face_normal_at_edge(k, b, e, f, outer)?.normal.value;
    let from = edge_point(k, b, e, 0.5)? - centre;
    Ok((radius > 0.0 && out.dot(from) > 0.0).then_some((centre, radius)))
}

/// Whether face `g` runs straight from an edge it shares with the sphere about `center`, in
/// each plane across a round of that edge ([`contact_depth`]): a flat face, or a face exactly on
/// a cone or a cylinder whose axis passes `center` within `tolerance`.
fn straight_from(
    k: &Kernel,
    b: &mut Brep,
    g: FaceId,
    center: Point3,
    tolerance: f64,
) -> Result<bool> {
    if outward_plane(k, b, g).is_ok() {
        return Ok(true);
    }
    let Some(Implicit::Cone { origin, axis, .. }) = exact_implicit_of(k, b, g)? else {
        return Ok(false);
    };
    let Ok(axis) = axis.unitize() else {
        return Ok(false);
    };
    Ok((center - origin).cross(axis).length() <= tolerance)
}

/// How far the sphere's centre `center` is above face `g` at the middle of its edge `q` on the
/// sphere, measured against `g`'s outward normal there (`over` of [`contact_depth`]); `None` for
/// a face with no outer side.
fn over_face(
    k: &Kernel,
    b: &mut Brep,
    g: FaceId,
    q: EdgeId,
    center: Point3,
) -> Result<Option<f64>> {
    let Some(outer) = crate::topology::face::p2::outer_faceuse(b, g)? else {
        return Ok(None);
    };
    let out = face_normal_at_edge(k, b, q, g, outer)?.normal.value;
    Ok(Some((edge_point(k, b, q, 0.5)? - center).dot(out)))
}

/// The cone of rays from `center` that holds everything a round of `size` takes off under the
/// sphere of `radius` about `center`, along the sphere's edge `q` with face `g`, which runs
/// straight from it ([`straight_from`]) and on which the round ends ([`keeps_its_contact`]): its
/// axis (unit) and its half angle. `None` where the ball's place is not found. The plan uses it
/// to tell which points of a wall's foot the round reaches ([`SphereWall::near`]).
///
/// In each plane across the round (through `center`, the ball's centre `c` and its contacts)
/// what the round takes off lies between the sphere from the edge to the ball's contact with it,
/// the ball from that contact to the one with `g`, and `g` back to the edge
/// ([`contact_depth`]). The contact with the sphere is on the line from `center` through `c`.
/// The sphere's arc from it to the edge and the ball's arc from it to the other contact leave it
/// along one tangent, each less than a half of its circle, whose centres are both on that line:
/// both stay on the edge's side of the line, and so does `g`'s straight piece between their
/// ends. `g` is a plane or a cone about an axis through `center`, so the edge is a circle
/// about that axis (a plane's about its normal through `center`) and the lines through the
/// contacts, all round, are a cone of rays about it. That cone is returned, about the axis's
/// direction that has the edge inside.
///
/// With `n` the outward normal of `g` at the edge's point `x` and `s = (x - center) . n`
/// ([`over_face`]), `g`'s line is `center + t l + s n` with `l` the unit vector along
/// `x - center - s n`, the edge at `t = sqrt(R^2 - s^2)`, and the ball's centre at
/// `t = sqrt((R - r)^2 - (s - r)^2)`, `s - r` above ([`contact_depth`]).
fn contact_rays(
    k: &Kernel,
    b: &mut Brep,
    g: FaceId,
    q: EdgeId,
    (center, radius): (Point3, f64),
    size: f64,
) -> Result<Option<(Vec3, f64)>> {
    let Some(outer) = crate::topology::face::p2::outer_faceuse(b, g)? else {
        return Ok(None);
    };
    let out = face_normal_at_edge(k, b, q, g, outer)?.normal.value;
    let from = edge_point(k, b, q, 0.5)? - center;
    let axis = if outward_plane(k, b, g).is_ok() {
        out
    } else if let Some(Implicit::Cone { axis, .. }) = exact_implicit_of(k, b, g)? {
        axis
    } else {
        return Ok(None);
    };
    let (Ok(axis), Ok(out)) = (axis.unitize(), out.unitize()) else {
        return Ok(None);
    };
    let over = from.dot(out);
    let inner = radius - size;
    // the squares of the edge's and of the ball's centre's place along `g`'s line
    let edge_along = radius * radius - over * over;
    let ball_along = inner * inner - (over - size) * (over - size);
    if !(inner > 0.0 && edge_along > 0.0 && ball_along >= 0.0) {
        return Ok(None);
    }
    let line = (from - out * over) * (1.0 / edge_along.sqrt());
    let contact = (line * ball_along.sqrt() + out * (over - size)) * (1.0 / inner);
    let rim = det::acos((axis.dot(from) / radius).clamp(-1.0, 1.0));
    let touch = det::acos(axis.dot(contact).clamp(-1.0, 1.0));
    // about the axis where the contact is further from it than the edge, about its opposite
    // where it is nearer
    Ok(Some(if touch >= rim {
        (axis, touch)
    } else {
        (axis * -1.0, crate::math::PI - touch)
    }))
}

/// Whether a round of the `picked` edges of the sphere about `center` has its contact with face
/// `g`, `contact` from `center`, on `g` ([`contact_depth`] holds only then): every other edge of
/// `g` lies on a sphere about `center` (within `tolerance`) of a radius less than `contact` by
/// more than `tolerance`, or is a seam of `g`, with `g` on both its sides, which ends nothing.
/// Each point of an edge on such a sphere is nearer `center` than the contact, so the
/// band of `g` from the rim to the contact, where the distance from `center` runs from the
/// sphere's radius down to `contact`, has no edge of `g` in it but the rim. An edge on anything
/// else (a pocket's wall, a face that ends the rim, a part of the rim that is not picked) is not
/// placed, and the answer is no.
fn keeps_its_contact(
    k: &Kernel,
    b: &mut Brep,
    g: FaceId,
    picked: &[EdgeId],
    center: Point3,
    contact: f64,
    tolerance: f64,
) -> Result<bool> {
    for e in face4::edges(b, g, None, false, None)? {
        if picked.contains(&e) {
            continue;
        }
        let (mut seam, mut nearer) = (true, false);
        for other in edge::faces(b, e, None)? {
            if other == g {
                continue;
            }
            seam = false;
            if let Some(Implicit::Sphere { centre, radius }) = exact_implicit_of(k, b, other)? {
                nearer |=
                    (centre - center).length() <= tolerance && radius + 2.0 * tolerance < contact;
            }
        }
        if !(seam || nearer) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// How near a point of `b` is to an edge to lie on it, for a round of `size`, as
/// [`WallColumn::tolerance`].
fn sphere_tolerance(k: &Kernel, b: &Brep, size: f64) -> f64 {
    vertex::corner::xsect_tol_3d_of_brep(k, b).max(1e-6 * size.max(1.0))
}

/// Each closed loop of wall feet on a sphere that a round of `size` on the convex edges `picked`
/// can run into (within [`REACH`] sizes of a picked edge of that sphere). Only what
/// [`contact_depth`] holds for: the material inside the sphere, on the other side of each picked
/// edge of it a face that runs straight from the edge ([`straight_from`]) and that a ball of
/// `size` fits against, and a sphere of more than the radius the wall is carried on by
/// ([`SphereWall::depth`]). The centre's height over the other face is taken `tolerance` lower
/// than it is at the edge's middle (so the contact deeper), as a cone's axis passes the centre
/// only within that. Where a round is not known to end on the face beside its rim
/// ([`keeps_its_contact`]) the wall is carried on by [`SPHERE_DEPTH`] sizes. The loop lies on
/// less than a half of the sphere, so the sphere within it projects within its outline. Empty
/// where there is none.
///
/// # Errors
/// [`SolidError::InvalidInput`] for no edges or a size not finite and positive; the kernel's
/// errors reading the faces, edges and surfaces.
pub fn plan_on_spheres(
    k: &Kernel,
    b: &mut Brep,
    picked: &[EdgeId],
    size: f64,
) -> Result<Vec<SphereWall>> {
    if picked.is_empty() || !(size.is_finite() && size > 0.0) {
        return Err(invalid("no edges, or a size not finite and positive"));
    }
    let mut out = Vec::new();
    let mut seen: Vec<FaceId> = Vec::new();
    for &e in picked {
        for f in edge::faces(b, e, None)? {
            if seen.contains(&f) {
                continue;
            }
            seen.push(f);
            let Some((center, radius)) = ball_of(k, b, f, e)? else {
                continue;
            };
            // the picked edges of this sphere, each with a face straight from it on its other
            // side, and the deepest of their rounds' contacts with those faces
            let tolerance = sphere_tolerance(k, b, size);
            let mut rims = Vec::new();
            let mut deepest = Some(0.0_f64);
            let mut kept = true;
            // the cone that holds what the rounds take off, where every rim has the same one
            let mut near: Option<Option<(Vec3, f64)>> = None;
            for &q in picked {
                let faces = edge::faces(b, q, None)?;
                if faces.contains(&f) {
                    rims.push(q);
                    let mut others = faces.into_iter().filter(|g| *g != f);
                    let contact = match (others.next(), others.next()) {
                        (Some(g), None) if straight_from(k, b, g, center, tolerance)? => {
                            let contact = over_face(k, b, g, q, center)?
                                .and_then(|over| contact_depth(radius, size, over - tolerance));
                            if let Some(depth) = contact {
                                let from = radius - depth;
                                kept &=
                                    keeps_its_contact(k, b, g, picked, center, from, tolerance)?;
                            }
                            let rays = contact_rays(k, b, g, q, (center, radius), size)?;
                            near = Some(match near {
                                None => rays,
                                Some(first) => first.zip(rays).and_then(|(a, c)| {
                                    let same = a.0.dot(c.0) >= 1.0 - SAME_RAYS
                                        && (a.1 - c.1).abs() <= SAME_RAYS;
                                    same.then_some(a)
                                }),
                            });
                            contact
                        }
                        _ => None,
                    };
                    deepest = deepest.zip(contact).map(|(d, c)| d.max(c));
                }
            }
            // the contact's depth where every round ends on the face beside its rim, the
            // rolling ball's whole width where one may run on past that face
            let Some(depth) = deepest.map(|d| {
                if kept {
                    d + SPHERE_MARGIN * size
                } else {
                    SPHERE_DEPTH * size
                }
            }) else {
                continue;
            };
            if radius <= depth {
                continue;
            }
            let mut feet = Vec::new();
            for g in face4::edges(b, f, None, false, None)? {
                if !picked.contains(&g) && is_concave_edge(k, b, g)? {
                    feet.push(g);
                }
            }
            if feet.is_empty() {
                continue;
            }
            for chain in loops(b, &feet)?.unwrap_or_default() {
                let feet: Vec<EdgeId> = chain.into_iter().map(|(g, _)| g).collect();
                let ball = (center, radius);
                // only where every round ends on the face beside its rim is its place known
                let near = near.flatten().filter(|_| kept);
                let wall = sphere_wall(k, b, f, ball, feet, &rims, (size, depth, near))?;
                if let Some(wall) = wall {
                    out.push(wall);
                }
            }
        }
    }
    Ok(out)
}

/// The [`SphereWall`] of the loop `feet` of face `f`, on the sphere of centre and radius `ball`,
/// for a `round` of a size that carries the wall on by a depth ([`SphereWall::depth`]) and takes
/// nothing off outside a cone of rays ([`contact_rays`], for [`SphereWall::near`]); `None` where
/// it is past the reach of the picked edges `rims` or on no half of the sphere.
fn sphere_wall(
    k: &Kernel,
    b: &mut Brep,
    f: FaceId,
    ball: (Point3, f64),
    feet: Vec<EdgeId>,
    rims: &[EdgeId],
    round: (f64, f64, Option<(Vec3, f64)>),
) -> Result<Option<SphereWall>> {
    let (center, radius) = ball;
    let (size, depth, rays) = round;
    let mut near = f64::INFINITY;
    // the longest step between samples, added to the box's margin ([`SPHERE_BOX`]: no bound)
    let mut step = 0.0_f64;
    let mut points = Vec::new();
    // each wall's outward normal at the middle of its foot
    let mut normals = Vec::new();
    for &g in &feet {
        for w in edge::faces(b, g, None)? {
            if w == f {
                continue;
            }
            if let Some(outer) = crate::topology::face::p2::outer_faceuse(b, w)? {
                if let Ok(n) = face_normal_at_edge(k, b, g, w, outer)?
                    .normal
                    .value
                    .unitize()
                {
                    normals.push(n);
                }
            }
        }
        let mut last: Option<Point3> = None;
        for i in 0..=SAMPLES {
            let p = edge_point(k, b, g, f64::from(i) / f64::from(SAMPLES))?;
            for &q in rims {
                near = near.min(edge_closest_point(k, b, q, p)?.closest.distance);
            }
            if let Some(last) = last {
                step = step.max((p - last).length());
            }
            last = Some(p);
            points.push(p);
        }
    }
    if near > REACH * size {
        return Ok(None);
    }
    let sum = points
        .iter()
        .fold(Vec3::new(0.0, 0.0, 0.0), |sum, p| sum + (*p - center));
    let Ok(up) = sum.unitize() else {
        return Ok(None);
    };
    let low = points
        .iter()
        .map(|p| (*p - center).dot(up))
        .fold(f64::INFINITY, f64::min);
    if !(low.is_finite() && low > step) {
        return Ok(None);
    }
    // the feet sampled finer, and the longest step between those samples, for the cut
    let mut finer = Vec::new();
    let mut fine = 0.0_f64;
    if rays.is_some() {
        let count = SAMPLES * NEAR_FINER;
        for &g in &feet {
            let mut last: Option<Point3> = None;
            for i in 0..=count {
                let p = edge_point(k, b, g, f64::from(i) / f64::from(count))?;
                if let Some(last) = last {
                    fine = fine.max((p - last).length());
                }
                last = Some(p);
                finer.push(p);
            }
        }
    }
    // the cut that parts the foot the round reaches from the rest
    let cut = || -> Option<(Point3, Vec3, Vec3)> {
        let (axis, angle) = rays?;
        let run = walls_run(&normals)?;
        // towards the rim along the sphere at the foot's middle: towards the cone's axis. The
        // plane holds the walls' direction and the sphere's tangent across that one, so that
        // it leaves the sphere there along the round's contact line
        let toward = axis - up * axis.dot(up);
        let normal = run.cross(up.cross(toward)).unitize().ok()?;
        let normal = if normal.dot(toward) < 0.0 {
            normal * -1.0
        } else {
            normal
        };
        let cosine = det::cos((angle + SPHERE_PAST * size / radius).min(crate::math::PI));
        let height = |p: &Point3| (*p - center).dot(normal);
        // the foot between two samples is no further from one of them than they are apart
        // (ARGUED: for an edge that is, between two samples, no longer than twice their
        // distance), so no lower than `fine` under it: the cut is placed under the foot
        // the round reaches, not under its samples
        let reached = finer
            .iter()
            .filter(|p| {
                let from = **p - center;
                from.dot(axis) >= cosine * from.length()
            })
            .map(height)
            .fold(f64::INFINITY, f64::min);
        let at = reached - SPHERE_BEHIND * size - fine;
        // (a filter on the samples: a cut that takes nothing off the foot is not made)
        (at.is_finite() && points.iter().any(|p| height(p) < at)).then_some((
            center + normal * at,
            normal,
            run,
        ))
    };
    let cut = cut();
    let grow = SPHERE_BOX * size + step;
    let outline: Vec<WallPiece> = points
        .iter()
        .map(|&p| WallPiece::Line { a: p, b: p })
        .collect();
    let bottom = center + up * (low - grow);
    let Some(box_corners) = box_around(&outline, bottom, up, grow) else {
        return Ok(None);
    };
    let height = radius + grow - (low - grow);
    // the cut's half of space: from a square in its plane about the point `at`, past the box's
    // farthest corner from it on every side
    let near = cut.and_then(|(at, normal, run)| {
        let [c0, c1, c2, c3] = box_corners;
        let top = up * height;
        let box_all = [c0, c1, c2, c3, c0 + top, c1 + top, c2 + top, c3 + top];
        let reach = box_all
            .into_iter()
            .map(|c| (c - at).length())
            .fold(0.0, f64::max)
            * 2.0;
        let u = normal.cross(up).unitize().ok()?;
        let v = normal.cross(u);
        let corners = [
            at - u * reach - v * reach,
            at + u * reach - v * reach,
            at + u * reach + v * reach,
            at - u * reach + v * reach,
        ];
        // behind the plane, where the rest of the wall carried on can lie: across the walls'
        // line the box's extent; along it from the box's outer end inwards, as far as a line
        // along the walls from a point of the rest's foot goes deeper under the sphere, down
        // to `depth`. A line that leaves the sphere at a point `c` along itself from the
        // middle passes `m` from the middle, `m^2 = R^2 - c^2`. With `h^2 = R^2 - (R -
        // depth)^2`, half the chord that touches the sphere of `R - depth`: for `c > h` the
        // line reaches that sphere after `c - sqrt(c^2 - h^2)`, and for `c <= h` it passes it
        // by and is deepest after `c`. Either is at most `h`. (From the finer samples, each
        // allowed one step: ARGUED, as the cut's place is.)
        let out = if run.dot(up) < 0.0 { run * -1.0 } else { run };
        let half = (2.0 * radius * depth - depth * depth).max(0.0).sqrt();
        let innermost = finer
            .iter()
            .filter(|p| (**p - at).dot(normal) <= fine)
            .map(|p| {
                let c = (*p - center).dot(out);
                let within = if c - fine > half {
                    (c - fine) - ((c - fine) * (c - fine) - half * half).sqrt()
                } else {
                    (c + fine).max(0.0).min(half)
                };
                within - (*p - at).dot(out)
            })
            .fold(f64::NEG_INFINITY, f64::max)
            + fine;
        if !innermost.is_finite() {
            return None;
        }
        let across = out.cross(normal);
        let (left, right) = box_all
            .into_iter()
            .map(|c| (c - at).dot(across))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        let outer = box_all
            .into_iter()
            .map(|c| (c - at).dot(out))
            .fold(f64::NEG_INFINITY, f64::max);
        let start = at + out * outer;
        let behind = [
            start + across * left,
            start + across * right,
            start + across * right - normal * reach,
            start + across * left - normal * reach,
        ];
        let length = outer + innermost;
        if !(length > 0.0 && right > left) {
            return None;
        }
        Some(NearCut {
            corners,
            normal,
            reach,
            behind,
            along: out * -1.0,
            length,
        })
    });
    Ok(Some(SphereWall {
        face: f,
        center,
        radius,
        feet,
        box_corners,
        up,
        height,
        // the wall's solid lies outside the ball: its normals on the sphere point to the centre
        depth,
        tolerance: sphere_tolerance(k, b, size),
        near,
    }))
}

/// The faces of `b` on `wall`'s sphere, and the middle of each edge between one of them and a
/// face off the sphere: their outline.
///
/// # Errors
/// The kernel's, reading the faces and edges.
pub fn sphere_faces(k: &Kernel, b: &Brep, wall: &SphereWall) -> Result<(Vec<FaceId>, Vec<Point3>)> {
    let mut on = Vec::new();
    for f in b.face_list().to_vec() {
        if let Some(Implicit::Sphere { centre, radius }) = exact_implicit_of(k, b, f)? {
            if (centre - wall.center).length() <= wall.tolerance
                && (radius - wall.radius).abs() <= wall.tolerance
            {
                on.push(f);
            }
        }
    }
    let mut outline = Vec::new();
    for e in b.edge_list().to_vec() {
        let faces = edge::faces(b, e, None)?;
        if faces.iter().any(|f| on.contains(f)) && !faces.iter().all(|f| on.contains(f)) {
            outline.push(edge_point(k, b, e, 0.5)?);
        }
    }
    Ok((on, outline))
}

/// Whether every one of `points` lies on a foot of `wall`, whose body `b` is.
///
/// # Errors
/// The kernel's, measuring the points from the feet.
pub fn on_feet(k: &Kernel, b: &mut Brep, wall: &SphereWall, points: &[Point3]) -> Result<bool> {
    for &p in points {
        let mut on = false;
        for &g in &wall.feet {
            on = on || edge_closest_point(k, b, g, p)?.closest.distance <= wall.tolerance;
        }
        if !on {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether a face of `b` lies on the plane of `wall`'s cut ([`SphereWall::near`]): a flat face
/// whose plane is that one, within [`SphereWall::tolerance`] at the face's own point and in the
/// normals' sine.
///
/// # Errors
/// The kernel's, reading the faces.
pub fn on_near_cut_face(k: &Kernel, b: &Brep, wall: &SphereWall) -> Result<bool> {
    let Some(NearCut { normal, .. }) = wall.near else {
        return Ok(false);
    };
    for f in b.face_list().to_vec() {
        if let Ok((point, out)) = outward_plane(k, b, f) {
            if out.cross(normal).length() <= SAME_PLANE && wall.on_near_cut(point) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sine and cosine of 10 degrees.
    const S10: f64 = 0.173_648_177_666_930_33;
    const C10: f64 = 0.984_807_753_012_208;

    fn along(d: Option<Vec3>, axis: Vec3) -> bool {
        d.is_some_and(|d| d.cross(axis).length() < 1e-12)
    }

    /// Walls swept along x, with normals along y and z, run along x: `M` is diag(0, 2, 2).
    #[test]
    fn walls_swept_along_a_line_run_along_it() {
        let v = Vec3::new;
        let normals = [
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 0.0),
            v(0.0, -1.0, 0.0),
            v(0.0, 0.0, -1.0),
        ];
        assert!(along(walls_run(&normals), v(1.0, 0.0, 0.0)));
    }

    /// Four walls that lean 10 degrees in about z, all round, run along z: `M` is
    /// diag(2 cos^2, 2 cos^2, 4 sin^2) = diag(1.94, 1.94, 0.12), smallest along z, and each
    /// normal has sin 10 = 0.174 along z, under [`RUN_SQUARE`].
    #[test]
    fn walls_that_lean_about_a_line_all_round_run_along_it() {
        let v = Vec3::new;
        let normals = [
            v(C10, 0.0, S10),
            v(0.0, C10, S10),
            v(-C10, 0.0, S10),
            v(0.0, -C10, S10),
        ];
        assert!(along(walls_run(&normals), v(0.0, 0.0, 1.0)));
    }

    /// A bar along x whose end wall stands with its sides (normals z, y, -y and -x) has no
    /// direction: whatever the line, one of z, y and x is at least `1 / sqrt 3 = 0.577` along
    /// it. Two walls 5 degrees apart (the cross product 0.087 long) have none either.
    #[test]
    fn walls_with_no_line_square_to_all_their_normals_have_no_run() {
        let v = Vec3::new;
        let bar = [
            v(0.0, 0.0, 1.0),
            v(0.0, 1.0, 0.0),
            v(0.0, -1.0, 0.0),
            v(-1.0, 0.0, 0.0),
        ];
        assert_eq!(walls_run(&bar), None);
        let close = [
            v(1.0, 0.0, 0.0),
            v(0.996_194_698_091_745_5, 0.087_155_742_747_658_17, 0.0),
        ];
        assert_eq!(walls_run(&close), None);
    }
}
