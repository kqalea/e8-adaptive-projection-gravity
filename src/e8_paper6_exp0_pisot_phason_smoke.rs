// =============================================================================
// Paper 6 Experiment 0: Pisot Conformal Self-Similarity, Phason-Hull Smoothing,
// 2D Entanglement-Corner Drift, and Large-Shear T1 Plastic Yield on D6 -> H3
// -----------------------------------------------------------------------------
// Single-file, zero-external-dependency Rust engine.
// Compile and run:
//   rustc -O e8_paper6_exp0_pisot_phason_smoke.rs -o e8_p6_exp0 && ./e8_p6_exp0
//
// Optional environment overrides:
//   P6_RINT=4.50   (default 4.00 => V_int = 223, 4V = 892, ~60 s on 8 cores;
//                   4.50 => V_int = 303, 4V = 1212, ~150 s on 8 cores)
//   P6_NTHREADS=8  (default available parallelism, capped at 8)
//
// Four tests in one run:
//   [Part 0] Gate G0-1: exact unreduced algebraic + numerical verification that
//            phi (NOT just phi^3!) is an exact unimodular automorphism of D6
//            (while failing on Z^6), yielding bit-identical proper Voronoi
//            complexes and Dirac spectra at eps = 0, ln(phi), 2 ln(phi), 3 ln(phi).
//   [Part 1A] Conformal breathing g(eps) = exp(2 eps) I_3 across eps in [0, 3 ln(phi)]
//             (spanning the Schwarzschild isotropic horizon Psi^2 = 4.000 ~ phi^3 = 4.236):
//             Frozen lattice vs. Adaptive breathing window w_perp = w_0 exp(eps).
//   [Part 1B] Phason-hull smoothed scan over one exact Pisot period eps in [0, ln(phi)]
//             (8 inversion-symmetric phason shifts c_perp^(p)): measures log-periodic
//             Fourier amplitude A_1 / mean for BOTH bulk vacuum density omega_core(eps)
//             AND 2D entanglement-corner area-law coefficient alpha_{1/2}(eps).
//   [Part 2]  Large unimodular shear g(eps) = diag(exp(eps), exp(-eps), 1) across
//             eps in [0, 0.60]: Paper-5 Frozen elastic solid vs. Proper Voronoi T1
//             reconnection vs. T1 + contravariant window |g^{-1/2} x_perp| <= w_0,
//             compared against the Z^3 rigid cubic control.
// =============================================================================

use std::collections::{HashMap, HashSet, VecDeque};
use std::f64::consts::PI;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

const W0: f64 = 0.80;
const M0: f64 = 0.05;
const RW: f64 = 1.00;
const LAM_MAIN: f64 = 1.20;

// =============================================================================
// Section 1: 3D vectors, D6 -> H3 projection, exact Pisot automorphism, BFS
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    #[inline]
    fn new(x: f64, y: f64, z: f64) -> Self { Self { x, y, z } }
    #[inline]
    fn zero() -> Self { Self::new(0.0, 0.0, 0.0) }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline]
    fn scale(self, s: f64) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline]
    fn dot(self, o: Self) -> f64 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    #[inline]
    fn norm2(self) -> f64 { self.dot(self) }
    #[inline]
    fn norm(self) -> f64 { self.norm2().sqrt() }
    #[inline]
    fn unit(self) -> Self {
        let n = self.norm();
        if n > 0.0 { self.scale(1.0 / n) } else { Self::zero() }
    }
}

#[inline]
fn comp(v: Vec3, i: usize) -> f64 {
    match i { 0 => v.x, 1 => v.y, _ => v.z }
}

#[inline]
fn d6_to_par_perp(n: [i32; 6]) -> (Vec3, Vec3) {
    let ax = (n[0] - n[1]) as f64;
    let bx = (n[4] + n[5]) as f64;
    let ay = (n[2] - n[3]) as f64;
    let by = (n[0] + n[1]) as f64;
    let az = (n[4] - n[5]) as f64;
    let bz = (n[2] + n[3]) as f64;
    (
        Vec3::new(0.5 * (ax + bx * PHI), 0.5 * (ay + by * PHI), 0.5 * (az + bz * PHI)),
        Vec3::new(0.5 * (ax + bx * PHI_BAR), 0.5 * (ay + by * PHI_BAR), 0.5 * (az + bz * PHI_BAR)),
    )
}

/// Exact integer D6 automorphism M_phi: par -> phi * par, perp -> (-1/phi) * perp.
/// Returns Some(n') if n' is integer and in D6; None otherwise (e.g. for odd Z^6 points).
fn d6_apply_mphi(n: [i32; 6]) -> Option<[i32; 6]> {
    let ax = n[0] - n[1];
    let bx = n[4] + n[5];
    let ay = n[2] - n[3];
    let by = n[0] + n[1];
    let az = n[4] - n[5];
    let bz = n[2] + n[3];
    // (a + b phi) * phi = b + (a + b) phi
    let axp = bx;
    let bxp = ax + bx;
    let ayp = by;
    let byp = ay + by;
    let azp = bz;
    let bzp = az + bz;
    let num = [byp + axp, byp - axp, bzp + ayp, bzp - ayp, bxp + azp, bxp - azp];
    if num.iter().any(|&v| v & 1 != 0) {
        return None;
    }
    let out = [num[0] / 2, num[1] / 2, num[2] / 2, num[3] / 2, num[4] / 2, num[5] / 2];
    let sum: i32 = out.iter().sum();
    if sum & 1 != 0 { return None; }
    Some(out)
}

/// Canonical unit-density rescaling factor a_0 at w_perp = W0 = 0.80.
#[inline]
fn canonical_a0() -> f64 {
    let rho0 = (16.0 * PI / (15.0 * SQRT5)) * W0.powi(3);
    rho0.powf(-1.0 / 3.0)
}

/// Exact D6 seed nearest to (par = 0, perp = c_perp).
fn d6_seed_for_cperp(c_perp: Vec3) -> [i32; 6] {
    let bx = -2.0 * c_perp.x / SQRT5;
    let by = -2.0 * c_perp.y / SQRT5;
    let bz = -2.0 * c_perp.z / SQRT5;
    let ax = 2.0 * PHI * c_perp.x / SQRT5;
    let ay = 2.0 * PHI * c_perp.y / SQRT5;
    let az = 2.0 * PHI * c_perp.z / SQRT5;
    let nr = [
        0.5 * (by + ax), 0.5 * (by - ax),
        0.5 * (bz + ay), 0.5 * (bz - ay),
        0.5 * (bx + az), 0.5 * (bx - az),
    ];
    let mut n = [0i32; 6];
    for k in 0..6 { n[k] = nr[k].round() as i32; }
    let sum: i32 = n.iter().sum();
    if sum & 1 != 0 {
        // Flip the coordinate with largest rounding error to restore even D6 parity
        let mut best_k = 0usize;
        let mut best_err = -1.0_f64;
        for k in 0..6 {
            let err = (nr[k] - n[k] as f64).abs();
            if err > best_err { best_err = err; best_k = k; }
        }
        if nr[best_k] >= n[best_k] as f64 { n[best_k] += 1; } else { n[best_k] -= 1; }
    }
    n
}

fn build_d6_bfs_steps() -> Vec<[i32; 6]> {
    let mut base: Vec<[i32; 6]> = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            for &si in &[-1, 1] {
                for &sj in &[-1, 1] {
                    let mut v = [0i32; 6];
                    v[i] = si;
                    v[j] = sj;
                    base.push(v);
                }
            }
        }
    }
    let mut extra: Vec<[i32; 6]> = Vec::new();
    for a in 0..base.len() {
        for b in (a + 1)..base.len() {
            let mut s = [0i32; 6];
            let mut l1 = 0;
            for k in 0..6 {
                s[k] = base[a][k] + base[b][k];
                l1 += s[k].abs();
            }
            if l1 > 0 && l1 <= 4 {
                let (par, perp) = d6_to_par_perp(s);
                if (perp.norm2() < 0.30 && par.norm2() < 12.0)
                    || (par.norm2() < 0.30 && perp.norm2() < 12.0)
                {
                    extra.push(s);
                }
            }
        }
    }
    base.extend(extra);
    base.sort();
    base.dedup();
    base
}

/// Generate D6 points in PROPER coordinates under anisotropic diagonal stretch
/// par_scale = (sx, sy, sz) (so proper_x = (par / a0) * par_scale) and
/// ellipsoidal perpendicular acceptance window:
///   |perp_scale * (perp - c_perp)| <= w_perp_lim,
/// returning (proper_pos, d6_index) sorted deterministically.
fn generate_d6_general(
    r_box_proper: f64,
    par_scale: [f64; 3],
    perp_scale: [f64; 3],
    c_perp: Vec3,
    w_perp_lim: f64,
    steps: &[[i32; 6]],
) -> Vec<(Vec3, [i32; 6])> {
    let a0 = canonical_a0();
    let min_ps = par_scale[0].min(par_scale[1]).min(par_scale[2]);
    let min_qs = perp_scale[0].min(perp_scale[1]).min(perp_scale[2]);
    let r_raw_max = r_box_proper * a0 / min_ps;
    let w_raw_max = w_perp_lim / min_qs;
    // Generous BFS buffer guarantees zero disconnected islands even when r_raw_max is small
    let r_bfs2 = (r_raw_max + 2.0).powi(2);
    let w_bfs2 = (w_raw_max + 2.0).powi(2);
    let r_box2 = r_box_proper * r_box_proper + 1e-12;
    let w_lim2 = w_perp_lim * w_perp_lim + 1e-12;
    // Optional scaled BFS bounds: at extreme compression (e.g. eps = 6 ln(phi),
    // s_- = 0.236) the raw-coordinate bounds explode, so explore using the
    // proper ball and the scaled window with the same +2 raw-step margins.
    let scaled_bfs = std::env::var("P6_BFS_SCALED").is_ok();
    let max_ps = par_scale[0].max(par_scale[1]).max(par_scale[2]);
    let max_qs = perp_scale[0].max(perp_scale[1]).max(perp_scale[2]);
    let r_margin = if scaled_bfs { 2.0 * max_ps / a0 } else { 0.0 };
    let w_margin = if scaled_bfs { 2.0 * max_qs } else { 0.0 };

    let seed = d6_seed_for_cperp(c_perp);
    let mut visited: HashSet<[i32; 6]> = HashSet::new();
    let mut queue: VecDeque<[i32; 6]> = VecDeque::new();
    visited.insert(seed);
    queue.push_back(seed);
    let mut out: Vec<(Vec3, [i32; 6])> = Vec::new();

    while let Some(cur) = queue.pop_front() {
        let (par, perp) = d6_to_par_perp(cur);
        let p_prop = Vec3::new(
            par.x * par_scale[0] / a0,
            par.y * par_scale[1] / a0,
            par.z * par_scale[2] / a0,
        );
        let dp = perp.sub(c_perp);
        let q_scaled = Vec3::new(dp.x * perp_scale[0], dp.y * perp_scale[1], dp.z * perp_scale[2]);
        if p_prop.norm2() <= r_box2 && q_scaled.norm2() <= w_lim2 {
            out.push((p_prop, cur));
        }
        for st in steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains(&nxt) { continue; }
            let (npar, nperp) = d6_to_par_perp(nxt);
            let ok = if scaled_bfs {
                let np = Vec3::new(
                    npar.x * par_scale[0] / a0,
                    npar.y * par_scale[1] / a0,
                    npar.z * par_scale[2] / a0,
                );
                let nq = Vec3::new(
                    (nperp.x - c_perp.x) * perp_scale[0],
                    (nperp.y - c_perp.y) * perp_scale[1],
                    (nperp.z - c_perp.z) * perp_scale[2],
                );
                np.norm2() <= (r_box_proper + r_margin).powi(2)
                    && nq.norm2() <= (w_perp_lim + w_margin).powi(2)
            } else {
                npar.norm2() <= r_bfs2 && nperp.sub(c_perp).norm2() <= w_bfs2
            };
            if ok {
                visited.insert(nxt);
                queue.push_back(nxt);
            }
        }
    }
    out.sort_by(|a, b| {
        a.0.norm2().partial_cmp(&b.0.norm2()).unwrap()
            .then_with(|| a.0.x.partial_cmp(&b.0.x).unwrap())
            .then_with(|| a.0.y.partial_cmp(&b.0.y).unwrap())
            .then_with(|| a.0.z.partial_cmp(&b.0.z).unwrap())
    });
    out
}

fn generate_cubic_stretched(r_box_proper: f64, par_scale: [f64; 3]) -> Vec<(Vec3, [i32; 6])> {
    let min_s = par_scale[0].min(par_scale[1]).min(par_scale[2]);
    let lim = (r_box_proper / min_s).ceil() as i32 + 1;
    let r2 = r_box_proper * r_box_proper + 1e-12;
    let mut out = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                let p = Vec3::new(
                    ix as f64 * par_scale[0],
                    iy as f64 * par_scale[1],
                    iz as f64 * par_scale[2],
                );
                if p.norm2() <= r2 {
                    out.push((p, [ix, iy, iz, 0, 0, 0]));
                }
            }
        }
    }
    out.sort_by(|a, b| {
        a.0.norm2().partial_cmp(&b.0.norm2()).unwrap()
            .then_with(|| a.0.x.partial_cmp(&b.0.x).unwrap())
            .then_with(|| a.0.y.partial_cmp(&b.0.y).unwrap())
            .then_with(|| a.0.z.partial_cmp(&b.0.z).unwrap())
    });
    out
}

// =============================================================================
// Section 2: Exact 3D Voronoi clipping and DEC complex
// =============================================================================

#[derive(Clone)]
struct PolyFace {
    verts: Vec<Vec3>,
    normal: Vec3,
    neighbor: Option<usize>,
}

struct ConvexPoly {
    faces: Vec<PolyFace>,
}

impl ConvexPoly {
    fn cube(center: Vec3, half: f64) -> Self {
        let p = [
            center.add(Vec3::new(-half, -half, -half)),
            center.add(Vec3::new(half, -half, -half)),
            center.add(Vec3::new(half, half, -half)),
            center.add(Vec3::new(-half, half, -half)),
            center.add(Vec3::new(-half, -half, half)),
            center.add(Vec3::new(half, -half, half)),
            center.add(Vec3::new(half, half, half)),
            center.add(Vec3::new(-half, half, half)),
        ];
        let faces = vec![
            PolyFace { verts: vec![p[0], p[3], p[2], p[1]], normal: Vec3::new(0.0, 0.0, -1.0), neighbor: None },
            PolyFace { verts: vec![p[4], p[5], p[6], p[7]], normal: Vec3::new(0.0, 0.0, 1.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[1], p[5], p[4]], normal: Vec3::new(0.0, -1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[3], p[7], p[6], p[2]], normal: Vec3::new(0.0, 1.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[0], p[4], p[7], p[3]], normal: Vec3::new(-1.0, 0.0, 0.0), neighbor: None },
            PolyFace { verts: vec![p[1], p[2], p[6], p[5]], normal: Vec3::new(1.0, 0.0, 0.0), neighbor: None },
        ];
        Self { faces }
    }

    fn max_radius2(&self, center: Vec3) -> f64 {
        let mut r2 = 0.0_f64;
        for f in &self.faces {
            for &v in &f.verts {
                let d2 = v.sub(center).norm2();
                if d2 > r2 { r2 = d2; }
            }
        }
        r2
    }

    fn clip_halfspace(&mut self, plane_pt: Vec3, normal: Vec3, neighbor_id: usize) {
        const EPS: f64 = 1e-11;
        let mut new_faces: Vec<PolyFace> = Vec::with_capacity(self.faces.len() + 1);
        let mut cap_pts: Vec<Vec3> = Vec::new();
        let mut any_outside = false;

        for face in &self.faces {
            let m = face.verts.len();
            if m < 3 { continue; }
            let mut dists = Vec::with_capacity(m);
            let mut has_in = false;
            let mut has_out = false;
            for &v in &face.verts {
                let d = v.sub(plane_pt).dot(normal);
                dists.push(d);
                if d > EPS { has_out = true; } else { has_in = true; }
            }
            if !has_out {
                for (idx, &d) in dists.iter().enumerate() {
                    if d.abs() <= EPS { cap_pts.push(face.verts[idx]); }
                }
                new_faces.push(face.clone());
                continue;
            }
            any_outside = true;
            if !has_in { continue; }
            let mut clipped: Vec<Vec3> = Vec::with_capacity(m + 1);
            for k in 0..m {
                let kn = (k + 1) % m;
                let va = face.verts[k];
                let vb = face.verts[kn];
                let da = dists[k];
                let db = dists[kn];
                let in_a = da <= EPS;
                let in_b = db <= EPS;
                if in_a {
                    if clipped.last().map_or(true, |p| p.sub(va).norm2() > 1e-20) { clipped.push(va); }
                    if da.abs() <= EPS { cap_pts.push(va); }
                }
                if in_a != in_b {
                    let t = da / (da - db);
                    let vh = va.add(vb.sub(va).scale(t));
                    if clipped.last().map_or(true, |p| p.sub(vh).norm2() > 1e-20) { clipped.push(vh); }
                    cap_pts.push(vh);
                }
            }
            if clipped.len() >= 2 && clipped[0].sub(*clipped.last().unwrap()).norm2() <= 1e-20 {
                clipped.pop();
            }
            if clipped.len() >= 3 {
                new_faces.push(PolyFace { verts: clipped, normal: face.normal, neighbor: face.neighbor });
            }
        }
        if !any_outside { return; }
        let mut uniq: Vec<Vec3> = Vec::new();
        for p in cap_pts {
            if !uniq.iter().any(|q| q.sub(p).norm2() < 1e-18) { uniq.push(p); }
        }
        if uniq.len() >= 3 {
            let mut c = Vec3::zero();
            for &p in &uniq { c = c.add(p); }
            c = c.scale(1.0 / uniq.len() as f64);
            let ref_v = if normal.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
            let u = normal.cross(ref_v).unit();
            let v = normal.cross(u).unit();
            uniq.sort_by(|a, b| {
                let da = a.sub(c);
                let db = b.sub(c);
                da.dot(v).atan2(da.dot(u)).partial_cmp(&db.dot(v).atan2(db.dot(u))).unwrap()
            });
            new_faces.push(PolyFace { verts: uniq, normal, neighbor: Some(neighbor_id) });
        }
        self.faces = new_faces;
    }

    fn extract_cell_data(&self, center: Vec3) -> (f64, Vec<(usize, f64, Vec3)>) {
        let mut vol = 0.0;
        let mut face_list = Vec::with_capacity(self.faces.len());
        for f in &self.faces {
            if f.verts.len() < 3 { continue; }
            let v0 = f.verts[0];
            let mut area_vec = Vec3::zero();
            for k in 1..(f.verts.len() - 1) {
                let e1 = f.verts[k].sub(v0);
                let e2 = f.verts[k + 1].sub(v0);
                area_vec = area_vec.add(e1.cross(e2));
            }
            let area = 0.5 * area_vec.dot(f.normal);
            if area > 1e-12 {
                let h = v0.sub(center).dot(f.normal);
                vol += (1.0 / 3.0) * area * h;
                if let Some(nb) = f.neighbor {
                    face_list.push((nb, area, f.normal));
                }
            }
        }
        (vol, face_list)
    }
}

#[derive(Clone, Copy)]
struct FaceRec {
    nb_local: Option<usize>,
    nb_pos: Vec3,
    n: Vec3,
    area: f64,
}

#[derive(Clone)]
struct DecComplex {
    pos: Vec<Vec3>,
    id6: Vec<[i32; 6]>,
    vol: Vec<f64>,
    edges: Vec<(usize, usize)>,
    star1: Vec<f64>,
    diag_sum: Vec<f64>,
    div_err: f64,
    /// Per-cell face records (fixed-topology re-derivation of star1 under a linear map).
    faces: Vec<Vec<FaceRec>>,
}

fn build_dec_complex_seq(pts_with_id: &[(Vec3, [i32; 6])], r_int: f64) -> DecComplex {
    let n_pts = pts_with_id.len();
    let is_int_v: Vec<bool> = pts_with_id.iter().map(|(p, _)| p.norm() <= r_int + 1e-12).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();
    let n_v = int_v.len();

    let mut vol_all = vec![1.0_f64; n_pts];
    let mut cell_faces: Vec<Vec<(usize, f64, Vec3)>> = vec![Vec::new(); n_pts];
    let mut max_div_err = 0.0_f64;
    let mut dist_idx: Vec<(f64, usize)> = Vec::with_capacity(256);

    for &i in &int_v {
        let pi = pts_with_id[i].0;
        dist_idx.clear();
        for (j, &(pj, _)) in pts_with_id.iter().enumerate() {
            if j != i {
                let d2 = pj.sub(pi).norm2();
                if d2 < 36.0 { dist_idx.push((d2, j)); }
            }
        }
        dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut poly = ConvexPoly::cube(pi, 3.5);
        for &(d2, j) in &dist_idx {
            if d2 > 4.0 * poly.max_radius2(pi) + 1e-8 { break; }
            let pj = pts_with_id[j].0;
            poly.clip_halfspace(pi.add(pj).scale(0.5), pj.sub(pi).unit(), j);
        }
        let (vol, faces) = poly.extract_cell_data(pi);
        let mut div_v = Vec3::zero();
        for (_, area, normal) in &faces { div_v = div_v.add(normal.scale(*area)); }
        let de = div_v.norm() / vol.powf(2.0 / 3.0);
        if de > max_div_err { max_div_err = de; }
        vol_all[i] = vol;
        cell_faces[i] = faces;
    }

    let mut edge_area_acc: HashMap<(usize, usize), (f64, usize)> = HashMap::new();
    let mut diag_sum = vec![0.0_f64; n_pts];
    for &i in &int_v {
        for (nb, area, _) in &cell_faces[i] {
            let j = *nb;
            let ekey = if i < j { (i, j) } else { (j, i) };
            let entry = edge_area_acc.entry(ekey).or_insert((0.0, 0));
            entry.0 += *area;
            entry.1 += 1;
            let l = pts_with_id[j].0.sub(pts_with_id[i].0).norm();
            if l > 1e-12 { diag_sum[i] += area / l; }
        }
    }

    let mut edges_orig: Vec<(usize, usize)> = edge_area_acc
        .iter()
        .filter(|(&(u, v), &(asum, cnt))| is_int_v[u] && is_int_v[v] && (asum / cnt as f64) > 1e-11)
        .map(|(&e, _)| e)
        .collect();
    edges_orig.sort();

    let mut v_to_int = vec![usize::MAX; n_pts];
    for (ii, &orig) in int_v.iter().enumerate() { v_to_int[orig] = ii; }

    let mut pos = Vec::with_capacity(n_v);
    let mut id6 = Vec::with_capacity(n_v);
    let mut vol = Vec::with_capacity(n_v);
    let mut diag_int = vec![0.0_f64; n_v];
    for &i in &int_v {
        pos.push(pts_with_id[i].0);
        id6.push(pts_with_id[i].1);
        vol.push(vol_all[i]);
        diag_int[v_to_int[i]] = diag_sum[i];
    }

    let mut edges = Vec::with_capacity(edges_orig.len());
    let mut star1 = Vec::with_capacity(edges_orig.len());
    for &(u, v) in &edges_orig {
        let (asum, cnt) = edge_area_acc[&(u, v)];
        let area = asum / cnt as f64;
        let l = pts_with_id[v].0.sub(pts_with_id[u].0).norm();
        let ui = v_to_int[u];
        let vi = v_to_int[v];
        edges.push(if ui < vi { (ui, vi) } else { (vi, ui) });
        star1.push(area / l);
    }

    let mut faces: Vec<Vec<FaceRec>> = Vec::with_capacity(n_v);
    for &i in &int_v {
        let mut fr = Vec::with_capacity(cell_faces[i].len());
        for &(nb, area, nrm) in &cell_faces[i] {
            fr.push(FaceRec {
                nb_local: if is_int_v[nb] { Some(v_to_int[nb]) } else { None },
                nb_pos: pts_with_id[nb].0,
                n: nrm,
                area,
            });
        }
        faces.push(fr);
    }

    DecComplex { pos, id6, vol, edges, star1, diag_sum: diag_int, div_err: max_div_err, faces }
}

/// Exact uniform conformal scaling of a frozen DEC complex by proper factor s = exp(eps).
fn scale_dec_frozen(dec: &DecComplex, s: f64) -> DecComplex {
    DecComplex {
        pos: dec.pos.iter().map(|p| p.scale(s)).collect(),
        id6: dec.id6.clone(),
        vol: dec.vol.iter().map(|v| v * s * s * s).collect(),
        edges: dec.edges.clone(),
        star1: dec.star1.iter().map(|x| x * s).collect(),
        diag_sum: dec.diag_sum.iter().map(|x| x * s).collect(),
        div_err: dec.div_err,
        faces: dec.faces.iter().map(|fs| fs.iter().map(|f| FaceRec {
            nb_local: f.nb_local,
            nb_pos: f.nb_pos.scale(s),
            n: f.n,
            area: f.area * s * s,
        }).collect()).collect(),
    }
}

/// Strict 1-hop frozen shear: map the eps=0 Voronoi vertices by
/// F = diag(sp, sm, 1) (det = 1) and re-derive A_f', l_e' and star1' = A_f'/l_e'
/// on the *frozen* topology (no T1 reconnection), with V' = det(F) V = V.
fn shear_dec_1hop(dec: &DecComplex, sp: f64, sm: f64) -> DecComplex {
    let pos: Vec<Vec3> = dec.pos.iter().map(|p| Vec3::new(p.x * sp, p.y * sm, p.z)).collect();
    let mut edge_area: HashMap<(usize, usize), f64> = HashMap::new();
    let mut edge_cnt: HashMap<(usize, usize), usize> = HashMap::new();
    let mut diag = vec![0.0_f64; dec.pos.len()];
    for u in 0..dec.pos.len() {
        for f in &dec.faces[u] {
            let nb_pos = if let Some(v) = f.nb_local {
                pos[v]
            } else {
                Vec3::new(f.nb_pos.x * sp, f.nb_pos.y * sm, f.nb_pos.z)
            };
            let l = nb_pos.sub(pos[u]).norm();
            if l < 1e-12 { continue; }
            // surface element: A' = A * det(F) * |F^{-T} n|, det(F) = 1
            let nn = Vec3::new(f.n.x / sp, f.n.y / sm, f.n.z);
            let ap = f.area * nn.norm();
            diag[u] += ap / l;
            if let Some(v) = f.nb_local {
                let ek = if u < v { (u, v) } else { (v, u) };
                *edge_area.entry(ek).or_insert(0.0) += ap;
                *edge_cnt.entry(ek).or_insert(0) += 1;
            }
        }
    }
    let mut star1 = vec![0.0_f64; dec.edges.len()];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let ek = if u < v { (u, v) } else { (v, u) };
        let a = *edge_area.get(&ek).unwrap_or(&0.0) / *edge_cnt.get(&ek).unwrap_or(&1) as f64;
        let l = pos[v].sub(pos[u]).norm();
        star1[eid] = if l > 1e-12 { a / l } else { 0.0 };
    }
    DecComplex {
        pos,
        id6: dec.id6.clone(),
        vol: dec.vol.clone(),
        edges: dec.edges.clone(),
        star1,
        diag_sum: diag,
        div_err: dec.div_err,
        faces: dec.faces.clone(),
    }
}

// =============================================================================
// Section 3: Complex arithmetic, Wilson-Dirac assembly, Hermitian eigensolver
// =============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct Cpx {
    re: f64,
    im: f64,
}

impl Cpx {
    #[inline]
    fn new(re: f64, im: f64) -> Self { Self { re, im } }
    #[inline]
    fn zero() -> Self { Self { re: 0.0, im: 0.0 } }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline]
    fn mul(self, o: Self) -> Self { Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re) }
    #[inline]
    fn scale(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
    #[inline]
    fn conj(self) -> Self { Self::new(self.re, -self.im) }
    #[inline]
    fn norm2(self) -> f64 { self.re * self.re + self.im * self.im }
    #[inline]
    fn abs(self) -> f64 { self.norm2().sqrt() }
}

#[inline]
fn beta_entry(i: usize, j: usize) -> Cpx {
    if i == j { Cpx::new(if i < 2 { 1.0 } else { -1.0 }, 0.0) } else { Cpx::zero() }
}

#[inline]
fn alpha_entry(axis: usize, i: usize, j: usize) -> Cpx {
    let (si, sj) = (i % 2, j % 2);
    if (i / 2) == (j / 2) { return Cpx::zero(); }
    match axis {
        0 => Cpx::new(if si == sj { 0.0 } else { 1.0 }, 0.0),
        1 => Cpx::new(0.0, if si == 0 && sj == 1 { -1.0 } else if si == 1 && sj == 0 { 1.0 } else { 0.0 }),
        2 => Cpx::new(if si == sj { if si == 0 { 1.0 } else { -1.0 } } else { 0.0 }, 0.0),
        _ => unreachable!(),
    }
}

fn hopping_block(e: Vec3, c: f64, d: f64) -> [[Cpx; 4]; 4] {
    let mut out = [[Cpx::zero(); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = Cpx::zero();
            for (axis, comp_v) in [e.x, e.y, e.z].iter().enumerate() {
                if *comp_v != 0.0 {
                    s = s.add(alpha_entry(axis, i, j).scale(*comp_v));
                }
            }
            let kin = Cpx::new(s.im * c, -s.re * c);
            let wil = beta_entry(i, j).scale(-d);
            out[i][j] = kin.add(wil);
        }
    }
    out
}

/// Standard proper-coordinate DEC Wilson-Dirac Hamiltonian H_W on a DecComplex.
fn assemble_h_proper(dec: &DecComplex) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let mut h = vec![Cpx::zero(); n * n];
    for u in 0..nv {
        let diag = M0 + 0.5 * RW * dec.diag_sum[u] / dec.vol[u];
        for i in 0..4 {
            h[(4 * u + i) * n + (4 * u + i)] = Cpx::new(if i < 2 { diag } else { -diag }, 0.0);
        }
    }
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        let e_uv = d3.scale(dec.star1[eid]);
        let blk_fwd = hopping_block(e_uv, c, d);
        let blk_bwd = hopping_block(e_uv.scale(-1.0), c, d);
        for i in 0..4 {
            for j in 0..4 {
                h[(4 * u + i) * n + (4 * v + j)] = blk_fwd[i][j];
                h[(4 * v + i) * n + (4 * u + j)] = blk_bwd[i][j];
            }
        }
    }
    h
}

/// Paper-5 exact covariant H_W[g] on a FROZEN flat complex under spatially constant
/// unimodular diagonal shear g = diag(exp(eps), exp(-eps), 1):
///   e_inv = diag(exp(-eps/2), exp(+eps/2), 1), sqrt_g = 1, U_spin = I_4,
///   Delta^{ij} = diag(exp(-eps)-1, exp(eps)-1, 0), zero-mean 2-hop D_i on all vertices.
fn assemble_h_frozen_shear(dec: &DecComplex, eps: f64) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let mut h = vec![Cpx::zero(); n * n];
    let ei = [(-0.5 * eps).exp(), (0.5 * eps).exp(), 1.0];
    let dj = [(-eps).exp() - 1.0, eps.exp() - 1.0, 0.0];

    let mut adj: Vec<Vec<(usize, f64, Vec3)>> = vec![Vec::new(); nv];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let dx = dec.pos[v].sub(dec.pos[u]);
        let s1 = dec.star1[eid];
        adj[u].push((v, s1, dx));
        adj[v].push((u, s1, dx.scale(-1.0)));
    }
    // Diagonal + 1-hop blocks (kinetic rescaled by e_inv, Wilson flat)
    for u in 0..nv {
        let diag = M0 + 0.5 * RW * dec.diag_sum[u] / dec.vol[u];
        for a in 0..4 {
            h[(4 * u + a) * n + (4 * u + a)] = Cpx::new(if a < 2 { diag } else { -diag }, 0.0);
        }
    }
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let d3_e = Vec3::new(d3.x * ei[0], d3.y * ei[1], d3.z * ei[2]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        let e_uv = d3_e.scale(dec.star1[eid]);
        let blk_fwd = hopping_block(e_uv, c, d);
        let blk_bwd = hopping_block(e_uv.scale(-1.0), c, d);
        for i in 0..4 {
            for j in 0..4 {
                h[(4 * u + i) * n + (4 * v + j)] = blk_fwd[i][j];
                h[(4 * v + i) * n + (4 * u + j)] = blk_bwd[i][j];
            }
        }
    }
    // 2-hop zero-mean metric Wilson correction
    for u in 0..nv {
        let nb = &adj[u];
        if nb.is_empty() { continue; }
        let vu = dec.vol[u];
        let mut terms: Vec<(usize, Vec3)> = Vec::with_capacity(nb.len() + 1);
        let mut sum_v = Vec3::zero();
        for &(v, sv, dxv) in nb {
            let wv = dxv.scale(sv);
            sum_v = sum_v.add(wv);
            terms.push((v, wv));
        }
        terms.push((u, sum_v.scale(-1.0)));
        for &(w, vw) in &terms {
            for &(v, vv) in &terms {
                let s = comp(vw, 0) * comp(vv, 0) * dj[0]
                      + comp(vw, 1) * comp(vv, 1) * dj[1]
                      + comp(vw, 2) * comp(vv, 2) * dj[2];
                if s == 0.0 { continue; }
                let pref = (0.5 * RW / (4.0 * vu)) * s / (dec.vol[w] * dec.vol[v]).sqrt();
                for a in 0..4 {
                    let sgn = if a < 2 { 1.0 } else { -1.0 };
                    h[(4 * w + a) * n + (4 * v + a)].re += sgn * pref;
                }
            }
        }
    }
    h
}

fn hermiticity_error(h: &[Cpx], n: usize) -> f64 {
    let mut mx = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let e = h[i * n + j].sub(h[j * n + i].conj()).abs();
            if e > mx { mx = e; }
        }
    }
    mx
}

fn tqli(d: &mut [f64], e: &mut [f64], n: usize, z: &mut [Cpx], zn: usize) {
    if n == 0 { return; }
    for i in 1..n { e[i - 1] = e[i]; }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() + dd == dd { break; }
                m += 1;
            }
            if m == l { break; }
            iter += 1;
            if iter > 120 { break; }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut deflated = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if zn > 0 {
                    for k in 0..zn {
                        let a = z[i * n + k];
                        let bv = z[(i + 1) * n + k];
                        z[i * n + k] = a.scale(c).sub(bv.scale(s));
                        z[(i + 1) * n + k] = a.scale(s).add(bv.scale(c));
                    }
                }
            }
            if !deflated {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
}

fn hermitian_eigen(a: &[Cpx], n: usize, want_vecs: bool) -> (Vec<f64>, Vec<Cpx>) {
    assert!(n >= 2);
    let mut m = a.to_vec();
    let mut q = if want_vecs {
        let mut qq = vec![Cpx::zero(); n * n];
        for i in 0..n { qq[i * n + i] = Cpx::new(1.0, 0.0); }
        qq
    } else {
        Vec::new()
    };

    for k in 0..(n - 2) {
        let mlen = n - k - 1;
        let mut nrm2 = 0.0_f64;
        for i in 0..mlen { nrm2 += m[(k + 1 + i) * n + k].norm2(); }
        let nrm = nrm2.sqrt();
        if nrm < 1e-300 { continue; }
        let x0 = m[(k + 1) * n + k];
        let phase = if x0.abs() > 0.0 { x0.scale(1.0 / x0.abs()) } else { Cpx::new(-1.0, 0.0) };
        let alpha = phase.scale(-nrm);
        let mut v = vec![Cpx::zero(); mlen];
        for i in 0..mlen { v[i] = m[(k + 1 + i) * n + k]; }
        v[0] = v[0].sub(alpha);
        let mut vv = 0.0_f64;
        for i in 0..mlen { vv += v[i].norm2(); }
        if vv < 1e-300 { continue; }
        let tau = 2.0 / vv;

        let mut tmp = vec![Cpx::zero(); mlen];
        for i in 0..mlen {
            let mut s = Cpx::zero();
            for j in 0..mlen { s = s.add(m[(k + 1 + i) * n + (k + 1 + j)].mul(v[j])); }
            tmp[i] = s;
        }
        let mut s = Cpx::zero();
        for i in 0..mlen { s = s.add(v[i].conj().mul(tmp[i])); }
        let tau2s = s.scale(tau * tau);
        for i in 0..mlen {
            for j in 0..mlen {
                let idx = (k + 1 + i) * n + (k + 1 + j);
                let vt = v[i].mul(tmp[j].conj());
                let tv = tmp[i].mul(v[j].conj());
                let vvij = v[i].mul(v[j].conj()).mul(tau2s);
                m[idx] = m[idx].sub(vt.add(tv).scale(tau)).add(vvij);
            }
        }
        for i in 0..mlen {
            let di = m[(k + 1 + i) * n + (k + 1 + i)];
            m[(k + 1 + i) * n + (k + 1 + i)] = Cpx::new(di.re, 0.0);
            for j in (i + 1)..mlen {
                let aij = m[(k + 1 + i) * n + (k + 1 + j)];
                let aji = m[(k + 1 + j) * n + (k + 1 + i)];
                let sym = Cpx::new(0.5 * (aij.re + aji.re), 0.5 * (aij.im - aji.im));
                m[(k + 1 + i) * n + (k + 1 + j)] = sym;
                m[(k + 1 + j) * n + (k + 1 + i)] = sym.conj();
            }
        }
        m[(k + 1) * n + k] = alpha;
        m[k * n + (k + 1)] = alpha.conj();
        for i in 1..mlen {
            m[(k + 1 + i) * n + k] = Cpx::zero();
            m[k * n + (k + 1 + i)] = Cpx::zero();
        }
        if want_vecs {
            for i in 0..n {
                let mut dot = Cpx::zero();
                for j in 0..mlen { dot = dot.add(q[i * n + k + 1 + j].mul(v[j])); }
                let dot_tau = dot.scale(tau);
                for j in 0..mlen {
                    q[i * n + k + 1 + j] = q[i * n + k + 1 + j].sub(dot_tau.mul(v[j].conj()));
                }
            }
        }
    }

    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];
    let mut psi = vec![0.0_f64; n];
    for i in 0..n { d[i] = m[i * n + i].re; }
    for i in 0..(n - 1) {
        let ec = m[(i + 1) * n + i];
        e[i + 1] = ec.abs();
        psi[i + 1] = psi[i] - ec.im.atan2(ec.re);
    }

    if !want_vecs {
        let mut dummy = Vec::new();
        tqli(&mut d, &mut e, n, &mut dummy, 0);
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        return (d, Vec::new());
    }

    let mut z = vec![Cpx::zero(); n * n];
    for i in 0..n { z[i * n + i] = Cpx::new(1.0, 0.0); }
    tqli(&mut d, &mut e, n, &mut z, n);

    for j in 0..n {
        for k in 0..n {
            let x = z[j * n + k];
            let ph = -psi[k];
            let (cs, sn) = (ph.cos(), ph.sin());
            z[j * n + k] = Cpx::new(x.re * cs - x.im * sn, x.re * sn + x.im * cs);
        }
    }
    let mut v = vec![Cpx::zero(); n * n];
    for j in 0..n {
        let zc = &z[j * n..(j + 1) * n];
        for i in 0..n {
            let qr = &q[i * n..(i + 1) * n];
            let mut s = Cpx::zero();
            for k in 0..n { s = s.add(qr[k].mul(zc[k])); }
            v[i * n + j] = s;
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap());
    let mut evals = vec![0.0_f64; n];
    let mut evecs = vec![Cpx::zero(); n * n];
    for (newj, &oldj) in idx.iter().enumerate() {
        evals[newj] = d[oldj];
        for i in 0..n { evecs[i * n + newj] = v[i * n + oldj]; }
    }
    (evals, evecs)
}

// =============================================================================
// Section 4: Observables -- omega_tot, omega_core, 2D entanglement alpha_{1/2}
// =============================================================================

#[inline]
fn binary_entropy_from_w(w: f64) -> f64 {
    if w <= 1e-30 { return 0.0; }
    let wc = w.min(0.25);
    let s = (1.0 - 4.0 * wc).max(0.0).sqrt();
    let lp = 0.5 * (1.0 + s);
    let lm = (2.0 * wc) / (1.0 + s);
    if lm <= 1e-300 { 0.0 } else { -(lp * (-lm).ln_1p() + lm * lm.ln()) }
}

#[derive(Clone, Copy, Debug)]
struct ConfigObs {
    nv: usize,
    ne: usize,
    #[allow(dead_code)]
    v_tot: f64,
    omega_tot: f64,
    omega_core: f64,
    alpha_half: f64,
    div_err: f64,
    herm_err: f64,
}

/// Evaluate spectral action densities (total + core r <= r_core) and optionally
/// 2D Dirac-sea entanglement area-law coefficient alpha_{1/2} at proper radius r_ent.
fn measure_config(
    dec: &DecComplex,
    h: &[Cpx],
    r_core: f64,
    do_entanglement: bool,
    r_ent: f64,
) -> ConfigObs {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let herr = hermiticity_error(h, n);
    let (ev, vecs) = hermitian_eigen(h, n, true);
    let inv_lam2 = 1.0 / (LAM_MAIN * LAM_MAIN);

    let s_tot: f64 = ev.iter().map(|&x| (-x * x * inv_lam2).exp()).sum();
    let v_tot: f64 = dec.vol.iter().sum();
    let omega_tot = s_tot / v_tot.max(1e-300);

    // Core local spectral action density (proper radius <= r_core)
    let mut num_core = 0.0_f64;
    let mut vol_core = 0.0_f64;
    for u in 0..nv {
        if dec.pos[u].norm() > r_core { continue; }
        vol_core += dec.vol[u];
        for m in 0..n {
            let fval = (-ev[m] * ev[m] * inv_lam2).exp();
            if fval < 1e-30 { continue; }
            let mut nrm2 = 0.0_f64;
            for a in 0..4 { nrm2 += vecs[(4 * u + a) * n + m].norm2(); }
            num_core += fval * nrm2;
        }
    }
    let omega_core = num_core / vol_core.max(1e-300);

    // Optional 2D entanglement area-law coefficient alpha_{1/2} at fixed proper radius r_ent
    let alpha_half = if do_entanglement {
        let neg: Vec<usize> = (0..n).filter(|&m| ev[m] < 0.0).collect();
        let mut cmat = vec![Cpx::zero(); n * n];
        for &m in &neg {
            for i in 0..n {
                let vi = vecs[i * n + m];
                if vi.re == 0.0 && vi.im == 0.0 { continue; }
                let row = i * n;
                for j in 0..n {
                    cmat[row + j] = cmat[row + j].add(vi.mul(vecs[j * n + m].conj()));
                }
            }
        }
        let t = 0.45 / 3.0_f64.sqrt();
        let obs_c = [
            Vec3::new(t, t, t),
            Vec3::new(t, -t, -t),
            Vec3::new(-t, t, -t),
            Vec3::new(-t, -t, t),
        ];
        let mut s_sum = 0.0_f64;
        let mut cnt = 0usize;
        for &oc in &obs_c {
            let sites: Vec<usize> = (0..nv).filter(|&u| dec.pos[u].sub(oc).norm() < r_ent).collect();
            if sites.len() < 2 { continue; }
            let idx: Vec<usize> = sites.iter().flat_map(|&u| (0..4).map(move |a| 4 * u + a)).collect();
            let k = idx.len();
            let mut ca = vec![Cpx::zero(); k * k];
            for i in 0..k {
                for j in 0..k { ca[i * k + j] = cmat[idx[i] * n + idx[j]]; }
            }
            let (lam, _) = hermitian_eigen(&ca, k, false);
            let mut s = 0.0_f64;
            for &x in &lam {
                let xc = x.clamp(0.0, 1.0);
                s += binary_entropy_from_w(xc * (1.0 - xc));
            }
            s_sum += s;
            cnt += 1;
        }
        let s_mean = s_sum / cnt.max(1) as f64;
        s_mean / (4.0 * 4.0 * PI * r_ent * r_ent)
    } else {
        0.0
    };

    ConfigObs {
        nv,
        ne: dec.edges.len(),
        v_tot,
        omega_tot,
        omega_core,
        alpha_half,
        div_err: dec.div_err,
        herm_err: herr,
    }
}

/// Parallel map over a list of tasks using up to `nthreads` worker threads.
fn par_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(
    items: &[T],
    nthreads: usize,
    f: F,
) -> Vec<R> {
    let m = items.len();
    if m == 0 { return Vec::new(); }
    let nt = nthreads.min(m).max(1);
    let mut results: Vec<Option<R>> = (0..m).map(|_| None).collect();
    let chunk = (m + nt - 1) / nt;
    std::thread::scope(|s| {
        for (t, rchunk) in results.chunks_mut(chunk).enumerate() {
            let start = t * chunk;
            let fref = &f;
            s.spawn(move || {
                for (i, slot) in rchunk.iter_mut().enumerate() {
                    *slot = Some(fref(&items[start + i]));
                }
            });
        }
    });
    results.into_iter().map(|x| x.expect("par_map slot")).collect()
}

/// Set of undirected core edges identified by canonical D6/Z3 integer vertex IDs.
fn core_edge_id_set(dec: &DecComplex, r_core: f64) -> HashSet<([i32; 6], [i32; 6])> {
    let mut set = HashSet::new();
    for &(u, v) in &dec.edges {
        if dec.pos[u].norm() <= r_core && dec.pos[v].norm() <= r_core {
            let a = dec.id6[u];
            let b = dec.id6[v];
            set.insert(if a < b { (a, b) } else { (b, a) });
        }
    }
    set
}

// =============================================================================
// Section 5: Main driver (Part 0, Part 1A, Part 1B, Part 2)
// =============================================================================

/// 32 deterministic uniform phason shifts inside the perpendicular window ball.
fn dsi_shifts(n: usize) -> Vec<Vec3> {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u1 = next();
        let u2 = next();
        let u3 = next();
        let z = 2.0 * u1 - 1.0;
        let phi = 2.0 * PI * u2;
        let rho = (1.0 - z * z).sqrt();
        let r = W0 * u3.cbrt();
        out.push(Vec3::new(r * rho * phi.cos(), r * rho * phi.sin(), r * z));
    }
    out
}

/// Fundamental Fourier amplitude A_1/mean and peak-to-peak (period = len(vals)).
fn dft_a1(vals: &[f64]) -> (f64, f64, f64) {
    let n = vals.len();
    let mean: f64 = vals.iter().sum::<f64>() / n as f64;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (j, &v) in vals.iter().enumerate() {
        let th = 2.0 * PI * j as f64 / n as f64;
        re += v * th.cos();
        im -= v * th.sin();
    }
    let a1 = 2.0 * (re * re + im * im).sqrt() / n as f64;
    let vmin = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let vmax = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (mean, a1 / mean.abs(), (vmax - vmin) / mean.abs())
}

/// Exp 0.1 deep dive: (1) geometry-only DSI scan (no diagonalisation);
/// (2) apples-to-apples 1-hop frozen vs T1 reconnection up to eps = 1.0.
fn run_deepdive() {
    let t_all = Instant::now();
    let nthreads: usize = std::env::var("P6_NTHREADS").ok().and_then(|x| x.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8));
    let ln_phi = PHI.ln();
    let steps = build_d6_bfs_steps();
    println!("=========================================================================");
    println!("Paper 6 Experiment 0.1 deep dive (--deepdive)");
    println!("  (1) geometry-only DSI scan: M_ph = 32 shifts, j = 0..8, R_int = 4.00 / 5.50");
    println!("  (2) apples-to-apples shear to eps = 1.0 at c_perp = (0.41, 0.73, 0.29)");
    println!("  threads = {}, ln(phi) = {:.6}", nthreads, ln_phi);
    println!("=========================================================================\n");

    // ---------------- Part 1: DSI geometry scan ----------------
    let m_ph = 32usize;
    let shifts = dsi_shifts(m_ph);
    let n_per = 8usize;
    let t1 = Instant::now();
    for &r_int in &[4.00_f64, 5.50] {
        let r_box = r_int + 3.0;
        println!("[DSI] R_int = {:.2}, R_box = {:.2}, M_ph = {}", r_int, r_box, m_ph);
        println!("[DSI]   j  eps/lnphi   <V>   2E/V   <mean diag/vol>   min_edge   <vol>");
        let mut diag_bar = vec![0.0_f64; n_per + 1];
        let mut coord_bar = vec![0.0_f64; n_per + 1];
        let mut v_bar = vec![0.0_f64; n_per + 1];
        for j in 0..=n_per {
            let eps = j as f64 * ln_phi / n_per as f64;
            let ss = eps.exp();
            let cs: Vec<Vec3> = shifts.iter().map(|c| c.scale(ss)).collect();
            let res = par_map(&cs, nthreads, |&c| {
                let pts = generate_d6_general(r_box, [ss, ss, ss], [1.0, 1.0, 1.0], c, W0 * ss, &steps);
                let dec = build_dec_complex_seq(&pts, r_int);
                let nv = dec.pos.len();
                let mut diag = 0.0_f64;
                for u in 0..nv { diag += dec.diag_sum[u] / dec.vol[u]; }
                diag /= nv as f64;
                let mut minl = f64::INFINITY;
                for &(u, v) in &dec.edges {
                    let l = dec.pos[v].sub(dec.pos[u]).norm();
                    if l < minl { minl = l; }
                }
                let mut mv = 0.0_f64;
                for u in 0..nv { mv += dec.vol[u]; }
                mv /= nv as f64;
                (nv as f64, 2.0 * dec.edges.len() as f64 / nv as f64, diag, minl, mv)
            });
            let mut vv = 0.0; let mut cc = 0.0; let mut dd = 0.0; let mut mm = 0.0; let mut vv2 = 0.0;
            for &(a, b, c_, d, e) in &res { vv += a; cc += b; dd += c_; if d < mm || mm == 0.0 { mm = d; } vv2 += e; }
            let m = m_ph as f64;
            v_bar[j] = vv / m; coord_bar[j] = cc / m; diag_bar[j] = dd / m;
            println!("[DSI]  {:2}   {:6.3}   {:6.1}  {:6.3}   {:+.6e}   {:.4e}   {:.5e}",
                     j, j as f64 / n_per as f64, vv / m, cc / m, dd / m, mm, vv2 / m);
        }
        let end = (diag_bar[n_per] - diag_bar[0]).abs() / diag_bar[0].abs();
        let (dm, da1, dptp) = dft_a1(&diag_bar[0..n_per]);
        println!("[DSI]   endpoint j=8 vs j=0: rel = {:.2e}; <diag/vol> mean = {:.6e}, A_1/mean = {:.4}%, peak-to-peak = {:.4}%",
                 end, dm, 100.0 * da1, 100.0 * dptp);
        println!("[DSI]   geometry-only DSI amplitude for R_int = {:.2} above\n", r_int);
    }
    println!("[DSI] part 1 complete ({:.1}s)\n", t1.elapsed().as_secs_f64());

    // ---------------- Part 2: apples-to-apples 1-hop shear ----------------
    let t2 = Instant::now();
    let r_int = 4.00_f64;
    let r_box = 7.00_f64;
    let r_core = 2.70_f64;
    let r_ent = 2.00_f64;
    let c_perp = Vec3::new(0.41, 0.73, 0.29);
    let pts_c0 = generate_d6_general(r_box, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], c_perp, W0, &steps);
    let dec_c0 = build_dec_complex_seq(&pts_c0, r_int);
    let h_c0 = assemble_h_proper(&dec_c0);
    let obs_c0 = measure_config(&dec_c0, &h_c0, r_core, false, r_ent);
    let base_edges = core_edge_id_set(&dec_c0, r_core);
    let pts_z0 = generate_cubic_stretched(r_box, [1.0, 1.0, 1.0]);
    let dec_z0 = build_dec_complex_seq(&pts_z0, r_int);
    let h_z0 = assemble_h_proper(&dec_z0);
    let obs_z0 = measure_config(&dec_z0, &h_z0, r_core, false, r_ent);
    let base_edges_z = core_edge_id_set(&dec_z0, r_core);
    println!("[Sh1] base: E8 V = {}, Z3 V = {}, c_perp = (0.41,0.73,0.29)", dec_c0.pos.len(), dec_z0.pos.len());

    #[derive(Clone)]
    struct Row2 {
        eps: f64,
        frz2: f64,
        frz1: f64,
        t1: f64,
        t1w: f64,
        z3: f64,
        flips: usize,
        md_t1: f64,
    }
    let eps_v: Vec<f64> = (0..=10).map(|j| j as f64 * 0.10).collect();
    let rows: Vec<Row2> = par_map(&eps_v, nthreads, |&eps| {
        let sp = (0.5 * eps).exp();
        let sm = (-0.5 * eps).exp();
        let h = assemble_h_frozen_shear(&dec_c0, eps);
        let o = measure_config(&dec_c0, &h, r_core, false, r_ent);
        let dec1 = shear_dec_1hop(&dec_c0, sp, sm);
        let h1 = assemble_h_proper(&dec1);
        let o1 = measure_config(&dec1, &h1, r_core, false, r_ent);
        let pts_t1 = generate_d6_general(r_box, [sp, sm, 1.0], [1.0, 1.0, 1.0], c_perp, W0, &steps);
        let dec_t1 = build_dec_complex_seq(&pts_t1, r_int);
        let h_t1 = assemble_h_proper(&dec_t1);
        let o_t1 = measure_config(&dec_t1, &h_t1, r_core, false, r_ent);
        let flips = base_edges.symmetric_difference(&core_edge_id_set(&dec_t1, r_core)).count();
        let mut md = 0.0_f64;
        for u in 0..dec_t1.pos.len() { md += dec_t1.diag_sum[u] / dec_t1.vol[u]; }
        md /= dec_t1.pos.len() as f64;
        let pts_t1w = generate_d6_general(r_box, [sp, sm, 1.0], [sm, sp, 1.0], c_perp, W0, &steps);
        let dec_t1w = build_dec_complex_seq(&pts_t1w, r_int);
        let h_t1w = assemble_h_proper(&dec_t1w);
        let o_t1w = measure_config(&dec_t1w, &h_t1w, r_core, false, r_ent);
        let pts_z = generate_cubic_stretched(r_box, [sp, sm, 1.0]);
        let dec_z = build_dec_complex_seq(&pts_z, r_int);
        let h_z = assemble_h_proper(&dec_z);
        let o_z = measure_config(&dec_z, &h_z, r_core, false, r_ent);
        let _ = base_edges_z.symmetric_difference(&core_edge_id_set(&dec_z, r_core)).count();
        Row2 {
            eps,
            frz2: o.omega_core - obs_c0.omega_core,
            frz1: o1.omega_core - obs_c0.omega_core,
            t1: o_t1.omega_core - obs_c0.omega_core,
            t1w: o_t1w.omega_core - obs_c0.omega_core,
            z3: o_z.omega_core - obs_z0.omega_core,
            flips,
            md_t1: md,
        }
    });
    println!("[Sh1] Delta_w_core = w_core(eps) - w_core(0), same 1-hop DEC normalisation:");
    println!("[Sh1]   eps    E8_Frz_2hop   E8_Frz_1hop   E8_T1_Reconn (flips)   E8_T1+Win     Z3_Reconn    <diag/vol>_T1");
    for r in &rows {
        println!("[Sh1]  {:4.2}   {:+11.4e}  {:+11.4e}   {:+11.4e} ({:3})   {:+11.4e}   {:+11.4e}   {:+.6e}",
                 r.eps, r.frz2, r.frz1, r.t1, r.flips, r.t1w, r.z3, r.md_t1);
    }
    println!("[Sh1] part 2 complete ({:.1}s)", t2.elapsed().as_secs_f64());
    println!("\n[Paper 6 Exp 0.1] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

fn all_edge_id_set(dec: &DecComplex) -> HashSet<([i32; 6], [i32; 6])> {
    let mut set = HashSet::new();
    for &(u, v) in &dec.edges {
        let a = dec.id6[u];
        let b = dec.id6[v];
        set.insert(if a < b { (a, b) } else { (b, a) });
    }
    set
}

fn fib_i32(k: i32) -> i32 {
    if k == 0 { return 0; }
    if k > 0 {
        let (mut a, mut b) = (0i32, 1i32);
        for _ in 1..k { let c = a + b; a = b; b = c; }
        b
    } else {
        let f = fib_i32(-k);
        if (-k) % 2 == 0 { -f } else { f }
    }
}

/// Full-rank diagonal D6 metric automorphism M_{k1,k2,k3} (in the d6_to_par_perp basis).
fn d6_apply_diag(n: [i32; 6], k1: i32, k2: i32, k3: i32) -> Option<[i32; 6]> {
    let ax = n[0] - n[1]; let bx = n[4] + n[5];
    let ay = n[2] - n[3]; let by = n[0] + n[1];
    let az = n[4] - n[5]; let bz = n[2] + n[3];
    let axp = ax * fib_i32(k1 - 1) + bx * fib_i32(k1);
    let bxp = ax * fib_i32(k1)     + bx * fib_i32(k1 + 1);
    let ayp = ay * fib_i32(k2 - 1) + by * fib_i32(k2);
    let byp = ay * fib_i32(k2)     + by * fib_i32(k2 + 1);
    let azp = az * fib_i32(k3 - 1) + bz * fib_i32(k3);
    let bzp = az * fib_i32(k3)     + bz * fib_i32(k3 + 1);
    let num = [byp + axp, byp - axp, bzp + ayp, bzp - ayp, bxp + azp, bxp - azp];
    if num.iter().any(|&v| v & 1 != 0) { return None; }
    let out = [num[0]/2, num[1]/2, num[2]/2, num[3]/2, num[4]/2, num[5]/2];
    if out.iter().sum::<i32>() & 1 != 0 { return None; }
    Some(out)
}

/// [G0-2] Full D6 three-dimensional rank-3 metric automorphism theorem:
/// generators (1,1,-2), (3,0,0), (3,-3,0); point set, mapped topology and spectrum.
fn run_g0_2() {
    let steps = build_d6_bfs_steps();
    let r_int = 4.00_f64;
    let r_box = 7.00_f64;
    let r_core = 2.70_f64;
    let r_ent = 2.00_f64;
    println!("=========================================================================");
    println!("Paper 6 [G0-2] D6 rank-3 diagonal metric automorphism theorem");
    println!("  M_(k1,k2,k3): par -> diag(phi^k1, phi^k2, phi^k3) par, perp -> diag(phi^-k1, ...) perp");
    println!("  generators: (1,1,-2) conformal-anisotropic, (3,0,0) Schwarzschild, (3,-3,0) e+ shear");
    println!("=========================================================================\n");
    let t0 = Instant::now();

    // 60/60 D6 roots and the odd Z^6 unit vector e_0
    for &(k1, k2, k3) in &[(1i32, 1i32, -2i32), (3, 0, 0), (3, -3, 0)] {
        let mut roots_ok = 0usize;
        for i in 0..6 {
            for j in (i + 1)..6 {
                for &si in &[-1i32, 1] {
                    for &sj in &[-1i32, 1] {
                        let mut v = [0i32; 6];
                        v[i] = si;
                        v[j] = sj;
                        if d6_apply_diag(v, k1, k2, k3).is_some() { roots_ok += 1; }
                    }
                }
            }
        }
        let e0 = d6_apply_diag([1, 0, 0, 0, 0, 0], k1, k2, k3);
        println!("[G0-2a] M({:2},{:2},{:2}): {}/60 D6 roots preserved; Z^6 e_0 -> {:?} (must be None)",
                 k1, k2, k3, roots_ok, e0);
        assert_eq!(roots_ok, 60, "roots not preserved for ({},{},{})", k1, k2, k3);
        assert!(e0.is_none(), "odd Z^6 vector preserved for ({},{},{})", k1, k2, k3);
    }

    let pts0 = generate_d6_general(r_box, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], Vec3::zero(), W0, &steps);
    let dec0 = build_dec_complex_seq(&pts0, r_int);
    let h0 = assemble_h_proper(&dec0);
    let obs0 = measure_config(&dec0, &h0, r_core, false, r_ent);
    println!("[G0-2] base: V = {}, E = {}, w_core = {:.8e}", dec0.pos.len(), dec0.edges.len(), obs0.omega_core);
    let topo0 = all_edge_id_set(&dec0);

    let mut all_pass = true;
    for &(k1, k2, k3) in &[(1i32, 1i32, -2i32), (3, 0, 0), (3, -3, 0)] {
        let sp1 = PHI.powi(k1); let sp2 = PHI.powi(k2); let sp3 = PHI.powi(k3);
        let qs1 = PHI.powi(-k1); let qs2 = PHI.powi(-k2); let qs3 = PHI.powi(-k3);
        if (k1, k2, k3) == (3, -3, 0) { std::env::set_var("P6_BFS_SCALED", "1"); }
        let pts = generate_d6_general(r_box, [sp1, sp2, sp3], [qs1, qs2, qs3], Vec3::zero(), W0, &steps);
        std::env::remove_var("P6_BFS_SCALED");
        let dec = build_dec_complex_seq(&pts, r_int);
        // point set: dec.pos is already the physical image of the base point set
        let mut pa: Vec<Vec3> = dec.pos.clone();
        let mut pb: Vec<Vec3> = dec0.pos.clone();
        let cmp = |a: &Vec3, b: &Vec3| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(a.z.total_cmp(&b.z));
        pa.sort_by(cmp); pb.sort_by(cmp);
        let mut max_dx = 0.0_f64;
        if pa.len() == pb.len() {
            for (a, b) in pa.iter().zip(pb.iter()) { let d = a.sub(*b).norm(); if d > max_dx { max_dx = d; } }
        } else { max_dx = f64::INFINITY; }
        // mapped topology
        let mut topo_m = HashSet::new();
        for &(u, v) in &dec.edges {
            let a = d6_apply_diag(dec.id6[u], k1, k2, k3).expect("id6 not in D6");
            let b = d6_apply_diag(dec.id6[v], k1, k2, k3).expect("id6 not in D6");
            topo_m.insert(if a < b { (a, b) } else { (b, a) });
        }
        let mapped_diff = topo0.symmetric_difference(&topo_m).count();
        // spectrum
        let h = assemble_h_proper(&dec);
        let obs = measure_config(&dec, &h, r_core, false, r_ent);
        let rel = (obs.omega_core - obs0.omega_core).abs() / obs0.omega_core.abs();
        let dec1 = shear_dec_1hop(&dec0, sp1, sp2);
        let h1 = assemble_h_proper(&dec1);
        let obs1 = measure_config(&dec1, &h1, r_core, false, r_ent);
        let rel_frz = (obs1.omega_core - obs0.omega_core).abs() / obs0.omega_core.abs();
        let ok = max_dx < 1e-11 && mapped_diff == 0 && rel < 1e-12;
        all_pass &= ok;
        println!("[G0-2b] M({:2},{:2},{:2}): V = {}, E = {}, max|dx| = {:.3e}, mapped_topo_diff = {}, rel_dw = {:.3e} (frozen-1hop {:.3e}) -> {}",
                 k1, k2, k3, dec.pos.len(), dec.edges.len(), max_dx, mapped_diff, rel, rel_frz,
                 if ok { "PASS" } else { "FAIL" });
    }
    println!("[G0-2] {}: D6 rank-3 metric automorphism theorem ({:.1}s)",
             if all_pass { "PASS" } else { "FAIL" }, t0.elapsed().as_secs_f64());
    if !all_pass { std::process::exit(1); }
}

fn main() {
    if std::env::args().any(|a| a == "--g0-2") {
        run_g0_2();
        return;
    }
    if std::env::args().any(|a| a == "--deepdive") {
        run_deepdive();
        return;
    }
    let t_all = Instant::now();
    let r_int: f64 = std::env::var("P6_RINT").ok().and_then(|s| s.parse().ok()).unwrap_or(4.00);
    let r_box: f64 = r_int + 3.0;
    let r_core: f64 = r_int - 1.30;
    let r_ent: f64 = 2.00;
    let nthreads: usize = std::env::var("P6_NTHREADS").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8));
    let ln_phi = PHI.ln();

    println!("=========================================================================");
    println!("Paper 6 Experiment 0: Pisot Conformal Self-Similarity, Phason-Hull");
    println!("  Smoothing, 2D Entanglement-Corner Drift, and Large-Shear T1 Yield");
    println!("  R_proper = {:.2}, R_box = {:.2}, R_core = {:.2}, R_ent = {:.2}, w0 = {:.2}",
             r_int, r_box, r_core, r_ent, W0);
    println!("  m_0 = {:.2}, r_W = {:.2}, Lam = {:.2}, threads = {}, ln(phi) = {:.6}",
             M0, RW, LAM_MAIN, nthreads, ln_phi);
    println!("=========================================================================\n");

    let steps = build_d6_bfs_steps();

    // =========================================================================
    // Part 0: Gate G0-1 -- Exact D6 Pisot phi-Automorphism (unreduced check)
    // =========================================================================
    let t0 = Instant::now();
    {
        // Algebraic check on all 60 D6 roots vs. odd Z^6 unit vector e_0
        let mut roots_ok = 0usize;
        for i in 0..6 {
            for j in (i + 1)..6 {
                for &si in &[-1, 1] {
                    for &sj in &[-1, 1] {
                        let mut v = [0i32; 6];
                        v[i] = si;
                        v[j] = sj;
                        if let Some(vp) = d6_apply_mphi(v) {
                            let (p1, q1) = d6_to_par_perp(v);
                            let (p2, q2) = d6_to_par_perp(vp);
                            let ep = p2.sub(p1.scale(PHI)).norm();
                            let eq = q2.sub(q1.scale(PHI_BAR)).norm();
                            assert!(ep < 1e-14 && eq < 1e-14, "M_phi projection mismatch");
                            roots_ok += 1;
                        }
                    }
                }
            }
        }
        let z6_e0_ok = d6_apply_mphi([1, 0, 0, 0, 0, 0]).is_some();
        println!("[G0-1a] Algebraic M_phi check: {}/60 D6 roots map strictly into D6 (Z^6 e_0 in Z^6? {})",
                 roots_ok, z6_e0_ok);
        assert_eq!(roots_ok, 60, "Not all D6 roots preserved by M_phi");
        assert!(!z6_e0_ok, "Odd Z^6 vector should NOT be preserved by M_phi^1");
    }

    let pisot_ks = [0usize, 1, 2, 3];
    let pisot_res: Vec<(usize, DecComplex, ConfigObs)> = par_map(&pisot_ks, nthreads, |&k| {
        let eps = k as f64 * ln_phi;
        let s = eps.exp();
        let pts = generate_d6_general(r_box, [s, s, s], [1.0, 1.0, 1.0], Vec3::zero(), W0 * s, &steps);
        let dec = build_dec_complex_seq(&pts, r_int);
        let h = assemble_h_proper(&dec);
        let obs = measure_config(&dec, &h, r_core, true, r_ent);
        (k, dec, obs)
    });
    let base_dec = &pisot_res[0].1;
    let base_obs = pisot_res[0].2;
    println!("[G0-1b] Direct unreduced Pisot revival check (eps = k * ln(phi), k = 0,1,2,3):");
    for (k, dec, obs) in &pisot_res {
        // The Pisot automorphism permutes the lattice sites, so the BFS order of the
        // accepted set is not preserved even though the *set* of proper coordinates is
        // identical.  Compare the two point sets in lexicographic order.
        let mut pa: Vec<Vec3> = dec.pos.clone();
        let mut pb: Vec<Vec3> = base_dec.pos.clone();
        let cmp = |a: &Vec3, b: &Vec3| {
            a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(a.z.total_cmp(&b.z))
        };
        pa.sort_by(cmp);
        pb.sort_by(cmp);
        let mut max_dx = 0.0_f64;
        if pa.len() == pb.len() {
            for (a, b) in pa.iter().zip(pb.iter()) {
                let d = a.sub(*b).norm();
                if d > max_dx { max_dx = d; }
            }
        } else {
            max_dx = f64::INFINITY;
        }
        let dw_tot = (obs.omega_tot - base_obs.omega_tot).abs() / base_obs.omega_tot.abs();
        let dw_core = (obs.omega_core - base_obs.omega_core).abs() / base_obs.omega_core.abs();
        let da_ent = (obs.alpha_half - base_obs.alpha_half).abs() / base_obs.alpha_half.abs();
        println!("[G0-1b]   k={} (eps={:.4}, s=phi^{}={:.4}): V={}, E={}, max|dx|={:.2e}, rel|d_w_tot|={:.2e}, rel|d_w_core|={:.2e}, rel|d_alpha|={:.2e}, div={:.2e}",
                 k, *k as f64 * ln_phi, k, (*k as f64 * ln_phi).exp(),
                 obs.nv, obs.ne, max_dx, dw_tot, dw_core, da_ent, obs.div_err);
        assert!(max_dx < 1e-11 && dw_tot < 1e-11 && dw_core < 1e-11 && da_ent < 1e-10,
                "G0-1b exact Pisot revival failed at k = {}", k);
        assert!(obs.div_err < 1e-13 && obs.herm_err < 1e-13, "G0-2 Voronoi/Herm failed");
    }
    println!("[G0-1] PASS: exact D6 Pisot period is Delta_eps = ln(phi) = {:.6} (3x finer than Z^6's 3 ln(phi)!), {:.1}s\n",
             ln_phi, t0.elapsed().as_secs_f64());

    // =========================================================================
    // Part 1A: Experiment 0-A -- Conformal Breathing across [0, 3 ln(phi)]
    //          (Frozen lattice vs. Adaptive breathing w_perp = w_0 exp(eps))
    // =========================================================================
    let t1a = Instant::now();
    let n_1a = 25usize; // includes exact k=0, 1, 2, 3 at j=0, 8, 16, 24!
    let eps_1a: Vec<f64> = (0..n_1a).map(|j| (j as f64) * (3.0 * ln_phi) / ((n_1a - 1) as f64)).collect();
    let res_1a: Vec<(f64, ConfigObs, ConfigObs)> = par_map(&eps_1a, nthreads, |&eps| {
        let s = eps.exp();
        // Frozen: exact uniform stretching of base_dec
        let dec_frz = scale_dec_frozen(base_dec, s);
        let h_frz = assemble_h_proper(&dec_frz);
        let obs_frz = measure_config(&dec_frz, &h_frz, r_core * s, false, r_ent);
        // Adaptive: reduce eps modulo ln(phi) using exact D6 automorphism (already verified in G0-1!)
        let k_red = (eps / ln_phi).floor();
        let eps_red = (eps - k_red * ln_phi).max(0.0);
        let s_red = eps_red.exp();
        let pts_ada = generate_d6_general(r_box, [s_red, s_red, s_red], [1.0, 1.0, 1.0], Vec3::zero(), W0 * s_red, &steps);
        let dec_ada = build_dec_complex_seq(&pts_ada, r_int);
        let h_ada = assemble_h_proper(&dec_ada);
        let obs_ada = measure_config(&dec_ada, &h_ada, r_core, false, r_ent);
        (eps, obs_frz, obs_ada)
    });

    println!("[Exp0-A] Conformal breathing g(eps) = exp(2 eps) I_3 across eps in [0, 3 ln(phi) = 1.4436]");
    println!("[Exp0-A]   Note: isotropic Schwarzschild horizon is Psi^2 = 4.000 => eps_H = ln(4) = 1.3863 (vs. phi^3 = 4.2361)");
    println!("[Exp0-A]   eps      exp(eps)  V_ada   w_tot_frz/w0  w_core_frz/w0  w_tot_ada/w0  w_core_ada/w0");
    let mut ada_core_min = f64::INFINITY;
    let mut ada_core_max = f64::NEG_INFINITY;
    for (eps, frz, ada) in &res_1a {
        let r_ft = frz.omega_tot / base_obs.omega_tot;
        let r_fc = frz.omega_core / base_obs.omega_core;
        let r_at = ada.omega_tot / base_obs.omega_tot;
        let r_ac = ada.omega_core / base_obs.omega_core;
        if r_ac < ada_core_min { ada_core_min = r_ac; }
        if r_ac > ada_core_max { ada_core_max = r_ac; }
        println!("[Exp0-A]  {:6.4}   {:7.4}   {:4}      {:9.5}      {:9.5}      {:9.5}      {:9.5}",
                 eps, eps.exp(), ada.nv, r_ft, r_fc, r_at, r_ac);
    }
    let frz_end = res_1a.last().unwrap().1.omega_core / base_obs.omega_core;
    println!("[Exp0-A] Summary ({:.1}s): Frozen collapses to {:.4}x at 3 ln(phi) ({:+.1}%);",
             t1a.elapsed().as_secs_f64(), frz_end, 100.0 * (frz_end - 1.0));
    println!("[Exp0-A]   Single-phase Adaptive stays bounded in [{:.4}x, {:.4}x] (peak-to-peak {:.2}%), exact 1.00000x at k*ln(phi)!\n",
             ada_core_min, ada_core_max, 100.0 * (ada_core_max - ada_core_min));

    // =========================================================================
    // Part 1B: Phason-Hull Smoothed Log-Periodic Scan over ONE Period [0, ln(phi)]
    //          Measures BOTH omega_core(eps) AND 2D entanglement alpha_{1/2}(eps)
    // =========================================================================
    let t1b = Instant::now();
    // 8 inversion-symmetric generic phason shifts (guarantees exact endpoint matching)
    let c0_half = [
        Vec3::new(0.41, 0.73, 0.29),
        Vec3::new(0.83, -0.37, 0.53),
        Vec3::new(-0.61, 0.47, 0.79),
        Vec3::new(0.23, -0.89, -0.43),
    ];
    let mut ph_shifts: Vec<Vec3> = Vec::with_capacity(8);
    for &c in &c0_half {
        ph_shifts.push(c);
        ph_shifts.push(c.scale(-1.0));
    }
    let n_per = 8usize; // 8 equally spaced points in [0, ln(phi)) for exact DFT + endpoint check
    let mut tasks_1b: Vec<(usize, usize, f64, Vec3)> = Vec::new();
    for j in 0..=n_per {
        let eps = (j as f64) * ln_phi / (n_per as f64);
        for (p, &c0) in ph_shifts.iter().enumerate() {
            tasks_1b.push((j, p, eps, c0));
        }
    }
    let raw_1b: Vec<ConfigObs> = par_map(&tasks_1b, nthreads, |&(_, _, eps, c0)| {
        let s = eps.exp();
        let c_perp = c0.scale(s);
        let pts = generate_d6_general(r_box, [s, s, s], [1.0, 1.0, 1.0], c_perp, W0 * s, &steps);
        let dec = build_dec_complex_seq(&pts, r_int);
        let h = assemble_h_proper(&dec);
        measure_config(&dec, &h, r_core, true, r_ent)
    });

    println!("[Exp0-Phason] Phason-hull smoothed Pisot period eps in [0, ln(phi)] (M_ph = {} shifts, R_ent = {:.2}):",
             ph_shifts.len(), r_ent);
    println!("[Exp0-Phason]  j  eps/ln(phi)  <V>    <w_core> +- SEM        <alpha_1/2> +- SEM       rel_w   rel_alpha");
    let mut w_bar = vec![0.0_f64; n_per + 1];
    let mut a_bar = vec![0.0_f64; n_per + 1];
    let m_ph = ph_shifts.len();
    for j in 0..=n_per {
        let mut ws = Vec::with_capacity(m_ph);
        let mut als = Vec::with_capacity(m_ph);
        let mut vsum = 0.0_f64;
        for p in 0..m_ph {
            let obs = raw_1b[j * m_ph + p];
            ws.push(obs.omega_core);
            als.push(obs.alpha_half);
            vsum += obs.nv as f64;
        }
        let wm = ws.iter().sum::<f64>() / m_ph as f64;
        let wsem = (ws.iter().map(|x| (x - wm).powi(2)).sum::<f64>() / (m_ph * (m_ph - 1)) as f64).sqrt();
        let am = als.iter().sum::<f64>() / m_ph as f64;
        let asem = (als.iter().map(|x| (x - am).powi(2)).sum::<f64>() / (m_ph * (m_ph - 1)) as f64).sqrt();
        w_bar[j] = wm;
        a_bar[j] = am;
        println!("[Exp0-Phason] {:2}   {:6.3}    {:5.1}  {:+.6e} +- {:.2e}  {:+.6e} +- {:.2e}  {:+.4}%  {:+.4}%",
                 j, j as f64 / n_per as f64, vsum / m_ph as f64, wm, wsem, am, asem,
                 100.0 * (wm / w_bar[0] - 1.0), 100.0 * (am / a_bar[0] - 1.0));
    }
    // Exact endpoint match check (j = 0 vs j = n_per) and DFT fundamental amplitude A_1 / mean
    let end_w_diff = (w_bar[n_per] - w_bar[0]).abs() / w_bar[0].abs();
    let end_a_diff = (a_bar[n_per] - a_bar[0]).abs() / a_bar[0].abs();
    let dft_a1 = |vals: &[f64]| -> (f64, f64, f64) {
        let mean: f64 = vals.iter().sum::<f64>() / vals.len() as f64;
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (j, &v) in vals.iter().enumerate() {
            let th = 2.0 * PI * j as f64 / vals.len() as f64;
            re += v * th.cos();
            im -= v * th.sin();
        }
        let a1 = 2.0 * (re * re + im * im).sqrt() / vals.len() as f64;
        let vmin = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let vmax = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        (mean, a1 / mean.abs(), (vmax - vmin) / mean.abs())
    };
    let (wm0, wa1, wptp) = dft_a1(&w_bar[0..n_per]);
    let (am0, aa1, aptp) = dft_a1(&a_bar[0..n_per]);
    println!("[Exp0-Phason] Endpoint periodicity check (j=0 vs j={}): rel_w = {:.2e}, rel_alpha = {:.2e}",
             n_per, end_w_diff, end_a_diff);
    println!("[Exp0-Phason] Fundamental Pisot log-periodic amplitude (period ln(phi), {:.1}s):",
             t1b.elapsed().as_secs_f64());
    println!("[Exp0-Phason]   Bulk vacuum energy <w_core>: mean = {:.6e}, A_1/mean = {:.4}%, peak-to-peak = {:.4}%",
             wm0, 100.0 * wa1, 100.0 * wptp);
    println!("[Exp0-Phason]   2D entanglement <alpha_1/2>: mean = {:.6e}, A_1/mean = {:.4}%, peak-to-peak = {:.4}%\n",
             am0, 100.0 * aa1, 100.0 * aptp);

    // =========================================================================
    // Part 2: Experiment 0-B -- Large Unimodular Shear g = diag(e^eps, e^-eps, 1)
    //         Frozen (Paper 5) vs. Proper Voronoi T1 vs. T1 + Contravariant Window
    //         + Z^3 Rigid Cubic Control
    // =========================================================================
    let t2 = Instant::now();
    let pts_z0 = generate_cubic_stretched(r_box, [1.0, 1.0, 1.0]);
    let dec_z0 = build_dec_complex_seq(&pts_z0, r_int);
    let h_z0 = assemble_h_proper(&dec_z0);
    let obs_z0 = measure_config(&dec_z0, &h_z0, r_core, false, r_ent);
    let base_core_edges_e8 = core_edge_id_set(base_dec, r_core);
    let base_core_edges_z3 = core_edge_id_set(&dec_z0, r_core);

    let eps_2: Vec<f64> = (0..=12).map(|j| j as f64 * 0.05).collect(); // 0.00 .. 0.60
    #[derive(Clone, Default)]
    struct ShearRow {
        eps: f64,
        e8_frz_dw: f64,
        e8_t1_dw: f64,
        e8_t1_flips: usize,
        e8_t1w_dw: f64,
        e8_t1w_flips: usize,
        z3_frz_dw: f64,
        z3_t1_dw: f64,
        z3_t1_flips: usize,
    }
    let rows_2: Vec<ShearRow> = par_map(&eps_2, nthreads, |&eps| {
        let sp = (0.5 * eps).exp();
        let sm = (-0.5 * eps).exp();
        // 1. E8 Frozen (Paper 5 exact covariant H_W[g] on fixed base_dec)
        let h_ef = assemble_h_frozen_shear(base_dec, eps);
        let obs_ef = measure_config(base_dec, &h_ef, r_core, false, r_ent);

        // 2. E8 Reconnected T1 (same spherical W0 window, proper Voronoi re-clipped)
        let pts_t1 = generate_d6_general(r_box, [sp, sm, 1.0], [1.0, 1.0, 1.0], Vec3::zero(), W0, &steps);
        let dec_t1 = build_dec_complex_seq(&pts_t1, r_int);
        let h_t1 = assemble_h_proper(&dec_t1);
        let obs_t1 = measure_config(&dec_t1, &h_t1, r_core, false, r_ent);
        let set_t1 = core_edge_id_set(&dec_t1, r_core);
        let flips_t1 = base_core_edges_e8.symmetric_difference(&set_t1).count();

        // 3. E8 Reconnected T1 + Contravariant E_perp window |g^{-1/2} x_perp| <= W0
        let pts_t1w = generate_d6_general(r_box, [sp, sm, 1.0], [sm, sp, 1.0], Vec3::zero(), W0, &steps);
        let dec_t1w = build_dec_complex_seq(&pts_t1w, r_int);
        let h_t1w = assemble_h_proper(&dec_t1w);
        let obs_t1w = measure_config(&dec_t1w, &h_t1w, r_core, false, r_ent);
        let set_t1w = core_edge_id_set(&dec_t1w, r_core);
        let flips_t1w = base_core_edges_e8.symmetric_difference(&set_t1w).count();

        // 4. Z^3 Frozen vs. Z^3 Proper Voronoi
        let h_zf = assemble_h_frozen_shear(&dec_z0, eps);
        let obs_zf = measure_config(&dec_z0, &h_zf, r_core, false, r_ent);
        let pts_zt = generate_cubic_stretched(r_box, [sp, sm, 1.0]);
        let dec_zt = build_dec_complex_seq(&pts_zt, r_int);
        let h_zt = assemble_h_proper(&dec_zt);
        let obs_zt = measure_config(&dec_zt, &h_zt, r_core, false, r_ent);
        let set_zt = core_edge_id_set(&dec_zt, r_core);
        let flips_zt = base_core_edges_z3.symmetric_difference(&set_zt).count();

        ShearRow {
            eps,
            e8_frz_dw: obs_ef.omega_core - base_obs.omega_core,
            e8_t1_dw: obs_t1.omega_core - base_obs.omega_core,
            e8_t1_flips: flips_t1,
            e8_t1w_dw: obs_t1w.omega_core - base_obs.omega_core,
            e8_t1w_flips: flips_t1w,
            z3_frz_dw: obs_zf.omega_core - obs_z0.omega_core,
            z3_t1_dw: obs_zt.omega_core - obs_z0.omega_core,
            z3_t1_flips: flips_zt,
        }
    });

    println!("[Exp0-B] Large unimodular shear g(eps) = diag(e^eps, e^-eps, 1), Delta_w_core = w_core(eps) - w_core(0):");
    println!("[Exp0-B]   eps    E8_Frozen     E8_T1_Reconn (flips)  E8_T1+Win (flips)    Z3_Frozen     Z3_Reconn (flips)");
    for r in &rows_2 {
        println!("[Exp0-B]  {:4.2}   {:+.5e}   {:+.5e} ({:3})    {:+.5e} ({:3})   {:+.5e}   {:+.5e} ({:3})",
                 r.eps, r.e8_frz_dw, r.e8_t1_dw, r.e8_t1_flips,
                 r.e8_t1w_dw, r.e8_t1w_flips, r.z3_frz_dw, r.z3_t1_dw, r.z3_t1_flips);
    }
    let r_end = rows_2.last().unwrap();
    println!("[Exp0-B] At eps = {:.2} ({:.1}s): |E8_T1|/|E8_Frz| = {:.3}, |E8_T1+Win|/|E8_Frz| = {:.3}, |Z3_Reconn|/|Z3_Frz| = {:.3}",
             r_end.eps, t2.elapsed().as_secs_f64(),
             r_end.e8_t1_dw.abs() / r_end.e8_frz_dw.abs().max(1e-300),
             r_end.e8_t1w_dw.abs() / r_end.e8_frz_dw.abs().max(1e-300),
             r_end.z3_t1_dw.abs() / r_end.z3_frz_dw.abs().max(1e-300));

    println!("\n[Paper 6 Exp 0] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}