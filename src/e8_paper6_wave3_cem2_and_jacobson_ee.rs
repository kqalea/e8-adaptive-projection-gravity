// =============================================================================
// E8 Planck lattice: Paper 5 Stage 0a -- spectral-action smoke test
//   One diagonalisation, three payoffs:
//     (1) the discrete spectral action S[A] = Tr F(H_W[U]) and its second
//         Duhamel variation S''[A],
//     (2) the Collins-2004 one-loop anisotropy test of the induced gauge
//         kinetic term Z_YM(k_hat, k_0) over Fibonacci directions
//         (64 = full work-order schedule, 16 = default runtime budget),
//     (3) the 3D Dirac area-law coefficient eta_{1/2} from the negative-energy
//         sea projector of the same free operator.
// -----------------------------------------------------------------------------
// Single-file Rust engine with zero external dependencies.
// Compile and run:
//   rustc -O e8_stage0a_spectral_action_smoke.rs -o e8_stage0a_smoke && ./e8_stage0a_smoke
//
// Conventions (locked by the Stage 0a work order):
//   H_W diagonal:      (m_0 + r_W/(2 V_u) sum_v star1(uv)) beta
//   H_W off-diagonal:  [ -i/(2 sqrt(V_u V_v)) (star1_uv (x_v - x_u) . alpha)
//                        - (r_W star1(uv)/(2 sqrt(V_u V_v))) beta ] U_uv
//   U_uv = exp(i A_uv), A_uv a real 1-form living on the internal edges.
//   Because the *entire* spinor hopping block is multiplied by the phase U_uv,
//   the exact Taylor expansion of H_W[exp(i eps A)] in eps is
//       H_1 = i A (.) H_0 ,   H_2 = -A^2 (.) H_0   (off-diagonal, diagonal 0)
//   which is exactly the locked perturbation of the work order. The Dirac
//   kinetic contraction is the DEC dual 1-form star1_uv (x_v - x_u), i.e. the
//   same object as dec_grad in Phase 9A-m2 (area * unit normal = star1 * dx);
//   on a unit cubic torus this reduces to the standard Wilson-Dirac dispersion:
//   H(k) = beta (m_0 + r_W sum_j (1 - cos k_j)) + sum_j alpha_j sin k_j.
//
// Spectral function:
//   F(lam) = exp(-lam^2/Lam^2),  F'(lam) = (-2 lam/Lam^2) F(lam),
//   F''(lam) = (4 lam^2/Lam^4 - 2/Lam^2) F(lam)
//   S'' = sum_m F'(lam_m) <m|H_2|m> + sum_{m,n} g[lam_m,lam_n] |<m|H_1|n>|^2,
//   g[a,b] = (F'(a)-F'(b))/(a-b),  g[a,a] = F''(a).
//
// Runtime knobs (defaults fit the one-minute budget on an idle 8-core M2):
//   P5_NMAIN=64 P5_NSIDE=24 reproduces the full work-order direction schedule.
//
// Self-deception gates (all printed with measured value and threshold):
//   [G1] Voronoi divergence closure, [G2] Hermiticity,
//   [G3] exact U(1) covariance, [G4] periodic-torus Bloch calibration,
//   [G5] pure-gauge S'' == 0, [G6] finite-difference second derivative,
//   [G7] packed cos+i sin transform and active-row equivalence,
//   [G8] eigensolver residual / orthonormality / analytic torus spectrum.
// =============================================================================

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

// -----------------------------------------------------------------------------
// Global physics parameters
// -----------------------------------------------------------------------------
const R_BOX: f64 = 7.0;          // ball radius of the ambient point set
const W_PERP: f64 = 0.80;        // canonical E8 -> H3 perpendicular width (D6)
const R_INT: f64 = 4.00;         // interior radius = radius of the 4V x 4V operator
const M0: f64 = 0.05;            // Dirac mass
static M0_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M0_SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn m0v() -> f64 {
    if M0_SET.load(std::sync::atomic::Ordering::Relaxed) {
        f64::from_bits(M0_BITS.load(std::sync::atomic::Ordering::Relaxed))
    } else { M0 }
}

#[inline]
fn set_m0(x: f64) {
    M0_BITS.store(x.to_bits(), std::sync::atomic::Ordering::Relaxed);
    M0_SET.store(true, std::sync::atomic::Ordering::Relaxed);
}
const RW: f64 = 1.0;             // Wilson parameter
const R_WIN: f64 = 3.30;         // radial window radius of the background field
const LAM_MAIN: f64 = 1.20;      // main spectral scale
const K0_SET: [f64; 3] = [0.35, 0.55, 0.75];
const N_DIR: usize = 64;         // Fibonacci directions
const AREA_RADII: [f64; 4] = [1.4, 1.8, 2.2, 2.6];

// =============================================================================
// Section 1: exact Z[phi] generation of the E8 -> H3 and Z^3 point sets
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ZPhiHalf {
    a: i64,
    b: i64,
}

impl ZPhiHalf {
    #[inline]
    fn new(a: i64, b: i64) -> Self { Self { a, b } }
    #[inline]
    fn to_par(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI) }
    #[inline]
    fn to_perp(self) -> f64 { 0.5 * (self.a as f64 + self.b as f64 * PHI_BAR) }
}

#[inline]
fn d6_to_par_perp(n: [i32; 6]) -> (Vec3, Vec3) {
    let x = ZPhiHalf::new((n[0] - n[1]) as i64, (n[4] + n[5]) as i64);
    let y = ZPhiHalf::new((n[2] - n[3]) as i64, (n[0] + n[1]) as i64);
    let z = ZPhiHalf::new((n[4] - n[5]) as i64, (n[2] + n[3]) as i64);
    (
        Vec3::new(x.to_par(), y.to_par(), z.to_par()),
        Vec3::new(x.to_perp(), y.to_perp(), z.to_perp()),
    )
}

fn build_d6_bfs_steps() -> Vec<[i32; 6]> {
    let mut steps: Vec<[i32; 6]> = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            for &si in &[-1, 1] {
                for &sj in &[-1, 1] {
                    let mut v = [0i32; 6];
                    v[i] = si;
                    v[j] = sj;
                    steps.push(v);
                }
            }
        }
    }
    let mut short_steps: Vec<[i32; 6]> = Vec::new();
    for a in 0..steps.len() {
        for b in (a + 1)..steps.len() {
            let mut s = [0i32; 6];
            let mut l1 = 0;
            for k in 0..6 {
                s[k] = steps[a][k] + steps[b][k];
                l1 += s[k].abs();
            }
            if l1 > 0 && l1 <= 4 {
                let (par, perp) = d6_to_par_perp(s);
                if perp.norm2() < 0.25 && par.norm2() < 12.0 {
                    short_steps.push(s);
                }
            }
        }
    }
    steps.extend(short_steps);
    steps.sort();
    steps.dedup();
    steps
}

fn sort_points_det(pts: &mut [Vec3]) {
    pts.sort_by(|a, b| {
        a.norm2()
            .partial_cmp(&b.norm2())
            .unwrap()
            .then_with(|| a.x.partial_cmp(&b.x).unwrap())
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
            .then_with(|| a.z.partial_cmp(&b.z).unwrap())
    });
}

/// Project the D6 sublattice of E8 onto the physical H3 space at perpendicular
/// width w_perp, with density normalised to exactly one point per unit volume.
fn generate_e8_h3_points(r_box_eff: f64, w_perp: f64) -> Vec<Vec3> {
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w_perp.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let w2 = w_perp * w_perp + 1e-12;

    let steps = build_d6_bfs_steps();
    let mut visited: HashMap<[i32; 6], Vec3> = HashMap::new();
    let mut queue: VecDeque<[i32; 6]> = VecDeque::new();
    let origin = [0i32; 6];
    visited.insert(origin, Vec3::zero());
    queue.push_back(origin);

    while let Some(cur) = queue.pop_front() {
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains_key(&nxt) { continue; }
            let (par, perp) = d6_to_par_perp(nxt);
            if perp.norm2() <= w2 && par.norm2() <= r_raw2 {
                visited.insert(nxt, par.scale(1.0 / a_raw));
                queue.push_back(nxt);
            }
        }
    }
    let mut pts: Vec<Vec3> = visited.into_values().collect();
    sort_points_det(&mut pts);
    pts
}

/// Equal-density cubic control lattice (density 1, same ball radius).
fn generate_cubic_points(r_box_eff: f64) -> Vec<Vec3> {
    let lim = r_box_eff.ceil() as i32;
    let r2 = r_box_eff * r_box_eff + 1e-12;
    let mut pts = Vec::new();
    for ix in -lim..=lim {
        for iy in -lim..=lim {
            for iz in -lim..=lim {
                let p = Vec3::new(ix as f64, iy as f64, iz as f64);
                if p.norm2() <= r2 { pts.push(p); }
            }
        }
    }
    sort_points_det(&mut pts);
    pts
}

// =============================================================================
// Section 2: exact 3D Voronoi clipping (copied from Phase 8.2 m3b)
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

// =============================================================================
// Section 3: primal DEC complex restricted to the interior vertex set
// =============================================================================

struct DecComplex {
    name: &'static str,
    pos: Vec<Vec3>,               // interior vertex positions
    vol: Vec<f64>,                // star0: Voronoi volume, per interior vertex
    edges: Vec<(usize, usize)>,   // interior-interior edges, u < v
    star1: Vec<f64>,              // star1(uv) = dual face area / edge length
    diag_sum: Vec<f64>,           // sum_v star1(uv) over ALL Voronoi neighbours
    div_err: f64,                 // max Voronoi divergence closure error
    mean_coord: f64,
}

fn build_dec_complex(pts: Vec<Vec3>, r_int: f64, name: &'static str) -> DecComplex {
    let n_pts = pts.len();
    let is_int_v: Vec<bool> = pts.iter().map(|p| p.norm() <= r_int).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();
    let n_v = int_v.len();

    let pts_arc = Arc::new(pts);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8);
    let chunk = (n_v + n_threads - 1) / n_threads;
    let mut handles = Vec::new();
    for t in 0..n_threads {
        let start = t * chunk;
        let end = ((t + 1) * chunk).min(n_v);
        if start >= end { continue; }
        let ids_slice = int_v[start..end].to_vec();
        let pts_ref = Arc::clone(&pts_arc);
        handles.push(thread::spawn(move || {
            let mut out = Vec::with_capacity(ids_slice.len());
            let mut dist_idx: Vec<(f64, usize)> = Vec::with_capacity(256);
            for &i in &ids_slice {
                let pi = pts_ref[i];
                dist_idx.clear();
                for (j, &pj) in pts_ref.iter().enumerate() {
                    if j != i {
                        let d2 = pj.sub(pi).norm2();
                        if d2 < 25.0 { dist_idx.push((d2, j)); }
                    }
                }
                dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let mut poly = ConvexPoly::cube(pi, 2.6);
                for &(d2, j) in &dist_idx {
                    if d2 > 4.0 * poly.max_radius2(pi) + 1e-8 { break; }
                    let pj = pts_ref[j];
                    poly.clip_halfspace(pi.add(pj).scale(0.5), pj.sub(pi).unit(), j);
                }
                let (vol, faces) = poly.extract_cell_data(pi);
                let mut div_v = Vec3::zero();
                for (_, area, normal) in &faces { div_v = div_v.add(normal.scale(*area)); }
                let div_err = div_v.norm() / vol.powf(2.0 / 3.0);
                out.push((i, vol, faces, div_err));
            }
            out
        }));
    }

    let mut vol_all = vec![1.0_f64; n_pts];
    let mut cell_faces: Vec<Vec<(usize, f64, Vec3)>> = vec![Vec::new(); n_pts];
    let mut max_div_err = 0.0_f64;
    for h in handles {
        for (i, vol, faces, de) in h.join().unwrap() {
            vol_all[i] = vol;
            cell_faces[i] = faces;
            max_div_err = max_div_err.max(de);
        }
    }
    let points = Arc::try_unwrap(pts_arc).unwrap();

    // dual face area accumulated per undirected edge
    let mut edge_area_acc: HashMap<(usize, usize), (f64, usize)> = HashMap::new();
    let mut diag_sum = vec![0.0_f64; n_pts];
    for &i in &int_v {
        for (nb, area, _) in &cell_faces[i] {
            let j = *nb;
            let ekey = if i < j { (i, j) } else { (j, i) };
            let entry = edge_area_acc.entry(ekey).or_insert((0.0, 0));
            entry.0 += *area;
            entry.1 += 1;
            let l = points[j].sub(points[i]).norm();
            if l > 1e-12 { diag_sum[i] += area / l; }
        }
    }

    let mut edges: Vec<(usize, usize)> = edge_area_acc
        .iter()
        .filter(|(&(u, v), &(asum, cnt))| is_int_v[u] && is_int_v[v] && (asum / cnt as f64) > 1e-11)
        .map(|(&e, _)| e)
        .collect();
    edges.sort();

    let mut star1 = Vec::with_capacity(edges.len());
    for &(u, v) in &edges {
        let (asum, cnt) = edge_area_acc[&(u, v)];
        let area = asum / cnt as f64;
        let l = points[v].sub(points[u]).norm();
        star1.push(area / l);
    }

    let mut pos = Vec::with_capacity(n_v);
    let mut vol = Vec::with_capacity(n_v);
    for &i in &int_v { pos.push(points[i]); vol.push(vol_all[i]); }
    let mut v_to_int = vec![usize::MAX; n_pts];
    for (ii, &orig) in int_v.iter().enumerate() { v_to_int[orig] = ii; }

    let mut diag_int = vec![0.0_f64; n_v];
    for &i in &int_v { diag_int[v_to_int[i]] = diag_sum[i]; }

    let mean_coord = if n_v > 0 { 2.0 * edges.len() as f64 / n_v as f64 } else { 0.0 };
    DecComplex { name, pos, vol, edges, star1, diag_sum: diag_int, div_err: max_div_err, mean_coord }
}

// =============================================================================
// Section 4: complex arithmetic, Dirac matrices, Wilson-Dirac assembly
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

/// beta = diag(1,1,-1,-1)
#[inline]
fn beta_entry(i: usize, j: usize) -> Cpx {
    if i == j { Cpx::new(if i < 2 { 1.0 } else { -1.0 }, 0.0) } else { Cpx::zero() }
}

/// alpha_x, alpha_y, alpha_z in the standard Dirac representation.
#[inline]
fn alpha_entry(axis: usize, i: usize, j: usize) -> Cpx {
    // sigma matrices inside the 2x2 off-diagonal blocks
    let (si, sj) = (i % 2, j % 2);
    let block = (i / 2) != (j / 2);
    if !block { return Cpx::zero(); }
    match axis {
        0 => Cpx::new(if si == sj { 0.0 } else { 1.0 }, 0.0),
        1 => Cpx::new(0.0, if si == 0 && sj == 1 { -1.0 } else if si == 1 && sj == 0 { 1.0 } else { 0.0 }),
        2 => Cpx::new(if (si == 0 && sj == 0) || (si == 1 && sj == 1) { if si == 0 { 1.0 } else { -1.0 } } else { 0.0 }, 0.0),
        _ => unreachable!(),
    }
}

/// 4x4 spinor hopping block of H_W[U=1] for an edge with unit direction e,
/// weight c = 1/(2 sqrt(V_u V_v)) and Wilson weight d = r_W star1 / (2 sqrt(V_u V_v)).
fn hopping_block(e: Vec3, c: f64, d: f64) -> [[Cpx; 4]; 4] {
    // -i c (e . alpha) - d beta
    let mut out = [[Cpx::zero(); 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = Cpx::zero();
            for (axis, comp) in [e.x, e.y, e.z].iter().enumerate() {
                if *comp != 0.0 {
                    s = s.add(alpha_entry(axis, i, j).scale(*comp));
                }
            }
            // multiply by -i c
            let kin = Cpx::new(s.im * c, -s.re * c);
            let wil = beta_entry(i, j).scale(-d);
            out[i][j] = kin.add(wil);
        }
    }
    out
}

/// Dense 4V x 4V Wilson-Dirac Hamiltonian H_W[U] on the interior DEC complex.
/// phases[e] is the U(1) link angle A_uv on edge e = (u,v); None means U = 1.
/// The diagonal sums star1 over ALL Voronoi neighbours (boundary included), i.e.
/// the Dirichlet convention psi_v = 0 for v outside the interior set; the
/// diagonal carries no link phase, so local U(1) covariance remains exact.
fn assemble_h(dec: &DecComplex, phases: Option<&[f64]>) -> Vec<Cpx> {
    let n = 4 * dec.pos.len();
    let mut h = vec![Cpx::zero(); n * n];
    for u in 0..dec.pos.len() {
        let diag = m0v() + 0.5 * RW * dec.diag_sum[u] / dec.vol[u];
        for i in 0..4 {
            h[(4 * u + i) * n + (4 * u + i)] = Cpx::new(if i < 2 { diag } else { -diag }, 0.0);
        }
    }
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        // Q1 ruling (carbon): the kinetic contraction carries star1, i.e. the
        // dual 1-form star1_uv (x_v - x_u) = A_uv n_uv of dec_grad (Phase 9A-m2).
        let e_uv = d3.scale(dec.star1[eid]);
        let blk_fwd = hopping_block(e_uv, c, d);
        let blk_bwd = hopping_block(e_uv.scale(-1.0), c, d);
        let (cu, ci) = match phases {
            Some(p) => (p[eid].cos(), p[eid].sin()),
            None => (1.0, 0.0),
        };
        let uu = Cpx::new(cu, ci);
        let uu_conj = Cpx::new(cu, -ci);
        for i in 0..4 {
            for j in 0..4 {
                h[(4 * u + i) * n + (4 * v + j)] = blk_fwd[i][j].mul(uu);
                h[(4 * v + i) * n + (4 * u + j)] = blk_bwd[i][j].mul(uu_conj);
            }
        }
    }
    h
}

fn hermiticity_error(h: &[Cpx], n: usize) -> (f64, f64) {
    let mut max_err = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let a = h[i * n + j];
            let b = h[j * n + i].conj();
            let e = a.sub(b).abs();
            if e > max_err { max_err = e; }
            if a.abs() > max_abs { max_abs = a.abs(); }
        }
    }
    (max_err, max_abs)
}

// =============================================================================
// Section 5: real symmetric tridiagonal eigensolver (implicit QL)
// =============================================================================

/// Diagonalise a real symmetric tridiagonal matrix (d diagonal, e subdiagonal
/// with e[0] unused / zero), accumulating the rotations into the rows of z
/// (row-major n x zn complex matrix). Pure eigenvalues: pass zn = 0.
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
                    // z is stored COLUMN-major (z[col * n + row]) so this update is contiguous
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

// =============================================================================
// Section 6: exact U(1) covariance, periodic-torus calibration, step-1 driver
// =============================================================================

/// Deterministic uniform pseudo-random value in [-1, 1).
fn lcg_next(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

/// Exact local U(1) covariance gate. For a pure-gauge link A_uv = phi_u - phi_v
/// (the gauge orbit of U = 1) the dressed operator must equal
/// G H[1] G^dag with G = diag(exp(i phi_u)). Returns (max error, max |H|).
fn gauge_covariance_error(dec: &DecComplex) -> (f64, f64) {
    let nv = dec.pos.len();
    let dim = 4 * nv;
    let mut seed: u64 = 0x0A11_CE55_1234_5678;
    let phi: Vec<f64> = (0..nv).map(|_| PI * lcg_next(&mut seed)).collect();
    let phases: Vec<f64> = dec.edges.iter().map(|&(u, v)| phi[u] - phi[v]).collect();
    let h_free = assemble_h(dec, None);
    let h_gauge = assemble_h(dec, Some(&phases));
    let mut max_err = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for u in 0..nv {
        for v in 0..nv {
            let g = Cpx::new((phi[u] - phi[v]).cos(), (phi[u] - phi[v]).sin());
            for a in 0..4 {
                for b in 0..4 {
                    let lhs = h_gauge[(4 * u + a) * dim + (4 * v + b)];
                    let rhs = h_free[(4 * u + a) * dim + (4 * v + b)].mul(g);
                    let e = lhs.sub(rhs).abs();
                    if e > max_err { max_err = e; }
                    if lhs.abs() > max_abs { max_abs = lhs.abs(); }
                }
            }
        }
    }
    (max_err, max_abs)
}

/// Dense Wilson-Dirac operator on a periodic n^3 torus with analytic DEC weights
/// (V = 1, star1 = 1, edge vector +-e_j). Calibrates the 4x4 spinor algebra.
fn torus_dense(n: usize, phases: Option<&[f64]>) -> Vec<Cpx> {
    let ns = n * n * n;
    let dim = 4 * ns;
    let mut h = vec![Cpx::zero(); dim * dim];
    let idx = |x: usize, y: usize, z: usize| (x * n + y) * n + z;
    let diag = m0v() + 3.0 * RW; // (1/2) r_W * (6 / 1) = 3 r_W
    for s in 0..ns {
        for i in 0..4 {
            h[(4 * s + i) * dim + (4 * s + i)] = Cpx::new(if i < 2 { diag } else { -diag }, 0.0);
        }
    }
    let mut eid = 0usize;
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let u = idx(x, y, z);
                let nb = [
                    (idx((x + 1) % n, y, z), Vec3::new(1.0, 0.0, 0.0)),
                    (idx(x, (y + 1) % n, z), Vec3::new(0.0, 1.0, 0.0)),
                    (idx(x, y, (z + 1) % n), Vec3::new(0.0, 0.0, 1.0)),
                ];
                for &(v, e) in nb.iter() {
                    let blk = hopping_block(e, 0.5, 0.5 * RW);
                    let blk_b = hopping_block(e.scale(-1.0), 0.5, 0.5 * RW);
                    let (cu, ci) = match phases {
                        Some(p) => (p[eid].cos(), p[eid].sin()),
                        None => (1.0, 0.0),
                    };
                    let uu = Cpx::new(cu, ci);
                    let uuc = Cpx::new(cu, -ci);
                    for i in 0..4 {
                        for j in 0..4 {
                            h[(4 * u + i) * dim + (4 * v + j)] = blk[i][j].mul(uu);
                            h[(4 * v + i) * dim + (4 * u + j)] = blk_b[i][j].mul(uuc);
                        }
                    }
                    eid += 1;
                }
            }
        }
    }
    h
}

/// Bloch plane-wave residual on the periodic torus: for any k on the n^3 lattice
/// and any 4-spinor u, H(e^{ik.x} u) must equal e^{ik.x} H_k u with
/// H_k = beta (m_0 + r_W sum_j (1 - cos k_j)) + sum_j alpha_j sin k_j.
fn torus_plane_wave_residual(n: usize) -> f64 {
    let h = torus_dense(n, None);
    let ns = n * n * n;
    let dim = 4 * ns;
    let k = [
        2.0 * PI / n as f64,
        4.0 * PI / n as f64,
        6.0 * PI / n as f64,
    ];
    let mut seed: u64 = 0xDEAD_BEEF_1234_5678;
    let mut u = [Cpx::zero(); 4];
    for a in 0..4 {
        u[a] = Cpx::new(lcg_next(&mut seed), lcg_next(&mut seed));
    }
    let mut psi = vec![Cpx::zero(); dim];
    for x in 0..n {
        for y in 0..n {
            for z in 0..n {
                let ph = k[0] * x as f64 + k[1] * y as f64 + k[2] * z as f64;
                let e = Cpx::new(ph.cos(), ph.sin());
                let s = (x * n + y) * n + z;
                for a in 0..4 {
                    psi[4 * s + a] = e.mul(u[a]);
                }
            }
        }
    }
    // analytic Bloch matrix applied to u
    let mut mfac = m0v();
    for j in 0..3 {
        mfac += RW * (1.0 - k[j].cos());
    }
    let mut hu = [Cpx::zero(); 4];
    for a in 0..4 {
        let mut sum = Cpx::zero();
        for b in 0..4 {
            let mut v = beta_entry(a, b).scale(mfac);
            for axis in 0..3 {
                v = v.add(alpha_entry(axis, a, b).scale(k[axis].sin()));
            }
            sum = sum.add(v.mul(u[b]));
        }
        hu[a] = sum;
    }
    let mut max_err = 0.0_f64;
    let mut max_norm = 0.0_f64;
    for s in 0..ns {
        let x = s / (n * n);
        let y = (s / n) % n;
        let z = s % n;
        let ph = k[0] * x as f64 + k[1] * y as f64 + k[2] * z as f64;
        let e = Cpx::new(ph.cos(), ph.sin());
        for a in 0..4 {
            let mut acc = Cpx::zero();
            for j in 0..dim {
                let hij = h[(4 * s + a) * dim + j];
                if hij.re != 0.0 || hij.im != 0.0 {
                    acc = acc.add(hij.mul(psi[j]));
                }
            }
            let target = e.mul(hu[a]);
            let err = acc.sub(target).abs();
            if err > max_err { max_err = err; }
            if target.abs() > max_norm { max_norm = target.abs(); }
        }
    }
    max_err / max_norm.max(1e-300)
}

fn print_geometry_stats(dec: &DecComplex) {
    let tag = dec.name;
    let v_mean: f64 = dec.vol.iter().sum::<f64>() / dec.vol.len() as f64;
    let v_min = dec.vol.iter().cloned().fold(f64::INFINITY, f64::min);
    let v_max = dec.vol.iter().cloned().fold(0.0_f64, f64::max);
    let s1_mean: f64 = dec.star1.iter().sum::<f64>() / dec.star1.len() as f64;
    let s1_min = dec.star1.iter().cloned().fold(f64::INFINITY, f64::min);
    let s1_max = dec.star1.iter().cloned().fold(0.0_f64, f64::max);
    println!(
        "[geom] {}: V_int = {} (4V = {}), E_int = {}, mean coordination = {:.3}, a_eff = {:.6}",
        tag,
        dec.pos.len(),
        4 * dec.pos.len(),
        dec.edges.len(),
        dec.mean_coord,
        v_mean.powf(1.0 / 3.0)
    );
    println!(
        "[geom] {} star0: mean {:.6} min {:.6} max {:.6} | star1: mean {:.6} min {:.6} max {:.6}",
        tag, v_mean, v_min, v_max, s1_mean, s1_min, s1_max
    );
}

fn run_ergodicity() {
        println!("\n[ergodicity] Stage 0a spatial-average (unique-ergodicity) test");
        let r_box_e: f64 = 8.2;
        let r_int_e: f64 = 5.2;
        let r_win_e: f64 = 3.0;
        let m_c: usize = std::env::var("P5E_M").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let n_dir_e: usize = std::env::var("P5E_NDIR").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let k0_e = K0_SET[1];
        let lam_e = [LAM_MAIN];
        let dirs = fibonacci_directions(n_dir_e);
        let cdirs = fibonacci_directions(m_c);
        let centers: Vec<Vec3> = cdirs.iter().map(|d| d.scale(0.70)).collect();
        println!("[ergodicity] R_box = {:.1}, R_int = {:.1}, R_win = {:.2}, |x_c| = 0.70, M = {}, {} dirs, k0 = {:.2}, Lam = {:.2}",
                 r_box_e, r_int_e, r_win_e, m_c, n_dir_e, k0_e, lam_e[0]);
        println!("[ergodicity] buffer |x_c| + R_win = {:.3} < R_int = {:.2}", 0.70 + r_win_e, r_int_e);

        let mut z_all: Vec<Vec<Vec<f64>>> = Vec::new();
        for (tag, dec, ev, vc, act) in [
            {
                let t0 = Instant::now();
                let d = build_dec_complex(generate_e8_h3_points(r_box_e, W_PERP), r_int_e, "E8 ergodicity");
                let n = 4 * d.pos.len();
                let h0 = assemble_h(&d, None);
                let (e, v) = hermitian_eigen(&h0, n);
                let a = active_rows(&d);
                println!("[ergodicity] E8: V = {}, 4V = {}, div = {:.2e}, herm = {:.2e}, eigen residual = {:.2e} ({:.1}s)",
                         d.pos.len(), n, d.div_err, hermiticity_error(&h0, n).0, eigen_residual(&h0, &e, &v, n), t0.elapsed().as_secs_f64());
                (String::from("E8"), d, e, v, a)
            },
            {
                let t0 = Instant::now();
                let d = build_dec_complex(generate_cubic_points(r_box_e), r_int_e, "Z3 ergodicity");
                let n = 4 * d.pos.len();
                let h0 = assemble_h(&d, None);
                let (e, v) = hermitian_eigen(&h0, n);
                let a = active_rows(&d);
                println!("[ergodicity] Z3: V = {}, 4V = {}, div = {:.2e}, herm = {:.2e}, eigen residual = {:.2e} ({:.1}s)",
                         d.pos.len(), n, d.div_err, hermiticity_error(&h0, n).0, eigen_residual(&h0, &e, &v, n), t0.elapsed().as_secs_f64());
                (String::from("Z3"), d, e, v, a)
            },
        ] {
            let mut zc: Vec<Vec<f64>> = Vec::new();
            let t1 = Instant::now();
            for (ci, &xc) in centers.iter().enumerate() {
                let bg = window_background_win(&dec, &ev, &vc, &act, &lam_e, xc, r_win_e)[0];
                let rows = scan_zym_win(&dec, &ev, &vc, &dirs, k0_e, &lam_e, &act, 8, xc, r_win_e);
                let nb = n_b_win(&dec, k0_e, xc, r_win_e);
                let z: Vec<f64> = rows.iter().map(|r| (r[0] - bg) / nb).collect();
                let (mz, cvz) = mean_cv(&z);
                println!("[ergodicity] {} centre {} x = ({:+.3},{:+.3},{:+.3}): mean Z = {:+.6e}, CV = {:.4}%",
                         tag, ci + 1, xc.x, xc.y, xc.z, mz, cvz);
                zc.push(z);
            }
            println!("[ergodicity] {} scan done in {:.1}s", tag, t1.elapsed().as_secs_f64());
            let sc: Vec<f64> = zc.iter().map(|z| mean_cv(z).1).collect();
            let sc_mean = sc.iter().sum::<f64>() / sc.len() as f64;
            let sc_min = sc.iter().cloned().fold(f64::INFINITY, f64::min);
            let sc_max = sc.iter().cloned().fold(0.0_f64, f64::max);
            println!("[ergodicity] {} single-centre CV: mean {:.4}%, min {:.4}%, max {:.4}%", tag, sc_mean, sc_min, sc_max);
            z_all.push(zc);
        }
        for m in [1usize, 2, 4, 8] {
            if m > m_c || m > z_all[0].len() { continue; }
            let mut cv = [0.0_f64; 2];
            for (li, zc) in z_all.iter().enumerate() {
                let bar: Vec<f64> = (0..n_dir_e)
                    .map(|i| (0..m).map(|c| zc[c][i]).sum::<f64>() / m as f64)
                    .collect();
                cv[li] = mean_cv(&bar).1;
            }
            println!("[ergodicity] m = {}: E8 CV(Z_bar) = {:.4}%, Z3 CV(Z_bar) = {:.4}%, ratio Z3/E8 = {:.3}",
                     m, cv[0], cv[1], cv[1] / cv[0].max(1e-300));
        }
}


// =============================================================================
// Section 7b: v2.0 geometry audit
//   (i)  the N(R) shell table behind V_int = 303 -> 645 (a geometric staircase,
//        not a code bug), with sum V_u conserved against the ball volume;
//   (ii) the single-cell Eq. (1) identity: the face-centroid tensor C_u = V_u I is
//        exact, while the edge-midpoint tensor G_u = 0.5 sum star1 dx dx carries a
//        traceless per-cell error E_u = G_u - V_u I that only cancels in lattice sums.
// =============================================================================

struct AuditCell {
    vol: f64,
    faces: Vec<(usize, f64, Vec3, Vec3)>, // (neighbour, face area, normal, area centroid)
}

/// Exact area-weighted centroid of a planar convex polygon.
fn poly_area_centroid(verts: &[Vec3], normal: Vec3) -> (f64, Vec3) {
    let v0 = verts[0];
    let mut a_sum = 0.0_f64;
    let mut c_sum = Vec3::zero();
    for k in 1..(verts.len() - 1) {
        let e1 = verts[k].sub(v0);
        let e2 = verts[k + 1].sub(v0);
        let a = 0.5 * e1.cross(e2).dot(normal);
        if a > 0.0 {
            let cc = v0.add(verts[k]).add(verts[k + 1]).scale(1.0 / 3.0);
            a_sum += a;
            c_sum = c_sum.add(cc.scale(a));
        }
    }
    if a_sum > 0.0 { (a_sum, c_sum.scale(1.0 / a_sum)) } else { (0.0, v0) }
}

fn build_audit_cells(points: &[Vec3], r_max: f64) -> Vec<Option<AuditCell>> {
    let n = points.len();
    let mut out: Vec<Option<AuditCell>> = (0..n).map(|_| None).collect();
    let ids: Vec<usize> = (0..n).filter(|&i| points[i].norm() <= r_max).collect();
    for &i in &ids {
        let pi = points[i];
        let mut dist_idx: Vec<(f64, usize)> = Vec::with_capacity(256);
        for (j, &pj) in points.iter().enumerate() {
            if j != i {
                let d2 = pj.sub(pi).norm2();
                if d2 < 25.0 { dist_idx.push((d2, j)); }
            }
        }
        dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut poly = ConvexPoly::cube(pi, 2.6);
        for &(d2, j) in &dist_idx {
            if d2 > 4.0 * poly.max_radius2(pi) + 1e-8 { break; }
            let pj = points[j];
            poly.clip_halfspace(pi.add(pj).scale(0.5), pj.sub(pi).unit(), j);
        }
        let mut vol = 0.0_f64;
        let mut faces = Vec::new();
        for f in &poly.faces {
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
                let h = v0.sub(pi).dot(f.normal);
                vol += (1.0 / 3.0) * area * h;
                if let Some(nb) = f.neighbor {
                    let (af, cf) = poly_area_centroid(&f.verts, f.normal);
                    faces.push((nb, af, f.normal, cf));
                }
            }
        }
        out[i] = Some(AuditCell { vol, faces });
    }
    out
}

fn frob3(a: [[f64; 3]; 3]) -> f64 { (a[0][0] * a[0][0] + a[0][1] * a[0][1] + a[0][2] * a[0][2]
    + a[1][0] * a[1][0] + a[1][1] * a[1][1] + a[1][2] * a[1][2]
    + a[2][0] * a[2][0] + a[2][1] * a[2][1] + a[2][2] * a[2][2]).sqrt() }

fn run_geom_audit() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.0 geometry audit (--geom-audit)");
    println!("  ambient R_box = 8.50 (>= 2.5 buffer around every audited cell)");
    println!("  V_int(R) shell table, face-centroid identity C_u = V_u I,");
    println!("  and the single-cell traceless error E_u = G_u - V_u I of the edge-midpoint form.");
    println!("=========================================================================\n");

    let pts_e = generate_e8_h3_points(8.5, W_PERP);
    let pts_z = generate_cubic_points(8.5);
    println!("[geom] E8 ambient {} points, Z3 ambient {} points", pts_e.len(), pts_z.len());
    let t0 = Instant::now();
    let cells_e = build_audit_cells(&pts_e, 6.0);
    let cells_z = build_audit_cells(&pts_z, 6.0);
    println!("[geom] Voronoi cells with full faces built in {:.2}s\n", t0.elapsed().as_secs_f64());

    println!("[shell] R      E8 N   E8 N/Vball  E8 sumV/Vball   Z3 N   Z3 N/Vball  Z3 sumV/Vball");
    for &r in &[3.0_f64, 3.5, 4.0, 4.5, 4.8, 5.0, 5.2, 5.5, 6.0] {
        let vball = 4.0 / 3.0 * PI * r.powi(3);
        let mut line = format!("[shell] {:.2}", r);
        for (pts, cells) in [(&pts_e, &cells_e), (&pts_z, &cells_z)] {
            let mut n = 0usize;
            let mut sv = 0.0_f64;
            for (i, p) in pts.iter().enumerate() {
                if p.norm() <= r {
                    n += 1;
                    if let Some(c) = &cells[i] { sv += c.vol; }
                }
            }
            line.push_str(&format!("  {:6}  {:10.6}  {:14.10}", n, n as f64 / vball, sv / vball));
        }
        println!("{}", line);
    }
    println!();

    for &r_int in &[4.5_f64, 5.2] {
        println!("[cell] Eq. (1) audit at R_int = {:.2}", r_int);
        let mut max_c = 0.0_f64;
        let mut max_tr = 0.0_f64;
        let mut max_norm = 0.0_f64;
        let mut sum_norm = 0.0_f64;
        let mut sum_norm2 = 0.0_f64;
        let mut cnt = 0usize;
        let mut core_o = [[0.0_f64; 3]; 3];
        let mut core_o_v = 0.0_f64;
        let mut core_x = [[0.0_f64; 3]; 3];
        let mut core_x_v = 0.0_f64;
        let x0 = Vec3::new(0.37, 0.53, 0.29);
        for (tag, pts, cells) in [("E8", &pts_e, &cells_e), ("Z3", &pts_z, &cells_z)] {
            let mut c_max = 0.0_f64; let mut tr_max = 0.0_f64; let mut n_max = 0.0_f64;
            let mut n_sum = 0.0_f64; let mut n_sum2 = 0.0_f64; let mut n_c = 0usize;
            let mut co = [[0.0_f64; 3]; 3]; let mut co_v = 0.0_f64;
            let mut cx = [[0.0_f64; 3]; 3]; let mut cx_v = 0.0_f64;
            for (i, p) in pts.iter().enumerate() {
                if p.norm() > r_int { continue; }
                let cell = match &cells[i] { Some(c) => c, None => continue };
                let pu = *p;
                let mut g = [[0.0_f64; 3]; 3];
                let mut c = [[0.0_f64; 3]; 3];
                for &(nb, a, nrm, cf) in &cell.faces {
                    let dx = pts[nb].sub(pu);
                    let l = dx.norm();
                    if l < 1e-12 { continue; }
                    let s1 = a / l;
                    let d = [dx.x, dx.y, dx.z];
                    let nn = [nrm.x, nrm.y, nrm.z];
                    let cfm = [cf.x - pu.x, cf.y - pu.y, cf.z - pu.z];
                    for r in 0..3 {
                        for q in 0..3 {
                            g[r][q] += 0.5 * s1 * d[r] * d[q];
                            c[r][q] += a * cfm[r] * nn[q];
                        }
                    }
                }
                let vol = cell.vol;
                let mut e = [[0.0_f64; 3]; 3];
                let mut cm = [[0.0_f64; 3]; 3];
                for r in 0..3 {
                    for q in 0..3 {
                        e[r][q] = g[r][q] - if r == q { vol } else { 0.0 };
                        cm[r][q] = c[r][q] - if r == q { vol } else { 0.0 };
                    }
                }
                c_max = c_max.max(frob3(cm) / vol);
                tr_max = tr_max.max((e[0][0] + e[1][1] + e[2][2]).abs() / vol);
                let en = frob3(e) / vol;
                n_max = n_max.max(en);
                n_sum += en;
                n_sum2 += en * en;
                n_c += 1;
                if pu.norm() <= 3.0 {
                    for r in 0..3 { for q in 0..3 { co[r][q] += e[r][q]; } }
                    co_v += vol;
                }
                if pu.sub(x0).norm() <= 3.0 {
                    for r in 0..3 { for q in 0..3 { cx[r][q] += e[r][q]; } }
                    cx_v += vol;
                }
            }
            let mean = if n_c > 0 { n_sum / n_c as f64 } else { 0.0 };
            let rms = if n_c > 0 { (n_sum2 / n_c as f64).sqrt() } else { 0.0 };
            println!("[cell] {}: N = {}, max||C-VI||/V = {:.3e} (expect < 1e-13), max|tr E|/V = {:.3e}",
                     tag, n_c, c_max, tr_max);
            println!("[cell] {}: ||E_u||_F/V_u  mean = {:.6e}, rms = {:.6e}, max = {:.6e}",
                     tag, mean, rms, n_max);
            println!("[cell] {}: core sum  origin(r<=3.0) ||sum E||/(sum V) = {:.3e}   off-centre(x0=(0.37,0.53,0.29)) = {:.3e}",
                     tag, frob3(co) / co_v.max(1e-300), frob3(cx) / cx_v.max(1e-300));
            if tag == "E8" {
                max_c = c_max; max_tr = tr_max; max_norm = n_max; sum_norm = n_sum; sum_norm2 = n_sum2;
                cnt = n_c; core_o = co; core_o_v = co_v; core_x = cx; core_x_v = cx_v;
            }
        }
        println!("[gate G1a] E8 max||C_u - V_u I||_F/V_u = {:.3e} (threshold < 1e-13)", max_c);
        assert!(max_c < 1e-13, "face-centroid identity failed: {:.3e}", max_c);
        println!("[gate G1b] E8 max|tr E_u|/V_u = {:.3e} (threshold < 1e-13)", max_tr);
        assert!(max_tr < 1e-13, "per-cell tracelessness failed: {:.3e}", max_tr);
        println!("[gate G1c] E8 origin-core cancellation = {:.3e} (threshold < 1e-13)",
                 frob3(core_o) / core_o_v.max(1e-300));
        assert!(frob3(core_o) / core_o_v.max(1e-300) < 1e-13, "I_h core cancellation failed");
        println!("[audit] E8 mean||E||/V = {:.6e}  rms = {:.6e}  max = {:.6e}  (N = {})",
                 sum_norm / cnt as f64, (sum_norm2 / cnt as f64).sqrt(), max_norm, cnt);
        println!("[audit] off-centre residual = {:.3e} (I_h does not apply)\n",
                 frob3(core_x) / core_x_v.max(1e-300));
    }
    println!("[geom-audit] complete, total {:.2}s", t_all.elapsed().as_secs_f64());
}


// =============================================================================
// Section 7c: v2.0 electric-sector audit
//   The 4D static Euclidean operator D4(w, eps) = Gamma4 (w + eps Phi) + H_0 has
//   {Gamma4, H_0} = 0 and [Gamma4, Phi] = 0, so D4^2 = (w + eps Phi)^2 + H_0^2
//   + eps Gamma4 [Phi, H_0].  Integrating the Euclidean frequency w analytically
//   (the eigenvalue differences do not depend on w) and dividing by
//   I0 = Lam/(2 sqrt(pi)) gives the exact second variation
//     S_E'' = -(2/Lam^2) sum_m e^{-lam_m^2/Lam^2} (Phi^2)_mm
//             + sum_mn K[lam_m, lam_n] (2 |Phi_mn|^2
//                                       + ((lam_m+lam_n)^2/Lam^2) |<m|Gamma4 Phi|n>|^2)
//   with K[a,b] = (e^{-b^2/Lam^2} - e^{-a^2/Lam^2})/(a^2 - b^2).  The normalization
//   is chosen so that the continuum limit is Z_E = Z_B = 1/(3 pi^{3/2} Lam).
// =============================================================================

#[inline]
fn gamma4_entry(i: usize, j: usize) -> Cpx {
    // Gamma4 = [[0, -i 1_2], [i 1_2, 0]]
    if (i / 2) == (j / 2) || (i % 2) != (j % 2) { return Cpx::zero(); }
    if i < 2 { Cpx::new(0.0, -1.0) } else { Cpx::new(0.0, 1.0) }
}

/// Kernel K[a,b] with the 4th-order Taylor branch for |a^2 - b^2| <= 1e-4 Lam^2.
#[inline]
fn k_lambda(a: f64, b: f64, lam: f64) -> f64 {
    let inv = 1.0 / (lam * lam);
    let x = a * a * inv;
    let y = b * b * inv;
    if (x - y).abs() <= 1e-4 {
        let xb = 0.5 * (x + y);
        let d = 0.5 * (x - y);
        inv * (-xb).exp() * (1.0 + d * d / 6.0 + d * d * d * d / 120.0)
    } else {
        ((-y).exp() - (-x).exp()) / (a * a - b * b)
    }
}

/// B_Phi = V^dag Phi V and B_GammaPhi = V^dag Gamma4 Phi V for a complex diagonal Phi.
fn electric_matrices(dec: &DecComplex, evecs: &[Cpx], phi_re: &[f64], phi_im: &[f64]) -> (Vec<Cpx>, Vec<Cpx>) {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let mut y = vec![Cpx::zero(); n * n];
    for u in 0..nv {
        let pr = phi_re[u];
        let pi = phi_im[u];
        if pr == 0.0 && pi == 0.0 { continue; }
        let ph = Cpx::new(pr, pi);
        for a in 0..4 {
            let row = (4 * u + a) * n;
            for m in 0..n { y[row + m] = ph.mul(evecs[(4 * u + a) * n + m]); }
        }
    }
    let mut y4 = vec![Cpx::zero(); n * n];
    for u in 0..nv {
        for i in 0..4 {
            for j in 0..4 {
                let g = gamma4_entry(i, j);
                if g.re == 0.0 && g.im == 0.0 { continue; }
                let src = (4 * u + j) * n;
                let dst = (4 * u + i) * n;
                for m in 0..n { y4[dst + m] = y4[dst + m].add(g.mul(y[src + m])); }
            }
        }
    }
    let mut b = vec![Cpx::zero(); n * n];
    let mut bg = vec![Cpx::zero(); n * n];
    for p in 0..n {
        for row in 0..n {
            let vc = evecs[row * n + p].conj();
            if vc.re == 0.0 && vc.im == 0.0 { continue; }
            let yr = row * n;
            let bp = p * n;
            for q in 0..n {
                b[bp + q] = b[bp + q].add(vc.mul(y[yr + q]));
                bg[bp + q] = bg[bp + q].add(vc.mul(y4[yr + q]));
            }
        }
    }
    (b, bg)
}

fn electric_s2(b: &[Cpx], bg: &[Cpx], evals: &[f64], n: usize, lam: f64) -> f64 {
    let inv = 1.0 / (lam * lam);
    let mut s = 0.0_f64;
    for m in 0..n {
        let lm = evals[m];
        let em = (-lm * lm * inv).exp();
        let mut diag = 0.0_f64;
        let row = m * n;
        for q in 0..n { diag += b[row + q].norm2(); }
        s -= 2.0 * inv * em * diag;
    }
    for m in 0..n {
        let lm = evals[m];
        let row = m * n;
        for q in 0..n {
            let bq = b[row + q];
            let bgq = bg[row + q];
            if bq.norm2() == 0.0 && bgq.norm2() == 0.0 { continue; }
            let lq = evals[q];
            let kk = k_lambda(lm, lq, lam);
            let sum = lm + lq;
            s += kk * (2.0 * bq.norm2() + sum * sum * inv * bgq.norm2());
        }
    }
    s
}

/// n-point Gauss-Legendre nodes and weights on [-1, 1] (Golub-Welsch).
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];
    for i in 1..n {
        let k = i as f64;
        e[i] = k / (4.0 * k * k - 1.0).sqrt();
    }
    let mut z = vec![Cpx::zero(); n * n];
    for i in 0..n { z[i * n + i] = Cpx::new(1.0, 0.0); }
    tqli(&mut d, &mut e, n, &mut z, n);
    let mut w = vec![0.0_f64; n];
    for i in 0..n { w[i] = 2.0 * z[i * n].norm2(); }
    // moment checks: sum w = 2, sum w x^2 = 2/3
    let sw: f64 = w.iter().sum();
    let sw2: f64 = w.iter().zip(d.iter()).map(|(wi, xi)| wi * xi * xi).sum();
    println!("[GL] n = {}, sum w = {:.16}, sum w x^2 = {:.16}", n, sw, sw2);
    assert!((sw - 2.0).abs() < 1e-12, "GL weights do not sum to 2: {:.3e}", sw - 2.0);
    assert!((sw2 - 2.0 / 3.0).abs() < 1e-12, "GL second moment wrong: {:.3e}", sw2 - 2.0 / 3.0);
    (d, w)
}

/// Exact second variation of the 4D spectral action via a finite difference in eps,
/// with the Euclidean frequency integrated by Gauss-Hermite quadrature.
fn electric_fd_second(evals: &[f64], b: &[Cpx], bg: &[Cpx], phi2: &[Cpx], lam: f64, eps: f64, gl: &(Vec<f64>, Vec<f64>)) -> f64 {
    let n = evals.len();
    let (x, w) = gl;
    let span = 6.0 * lam;
    let s_of = |ep: f64| -> f64 {
        let mut total = 0.0_f64;
        for (xi, wi) in x.iter().zip(w.iter()) {
            let omega = span * xi;
            // M = diag(omega^2 + lam^2) + 2 ep omega B + ep^2 Phi2 + ep (lam_p + lam_q) Bg
            let mut m = vec![Cpx::zero(); n * n];
            for p in 0..n {
                for q in 0..n {
                    let diag = if p == q { omega * omega + evals[p] * evals[p] } else { 0.0 };
                    let val = Cpx::new(diag, 0.0)
                        .add(b[p * n + q].scale(2.0 * ep * omega))
                        .add(phi2[p * n + q].scale(ep * ep))
                        .add(bg[p * n + q].scale(ep * (evals[p] + evals[q])));
                    m[p * n + q] = val;
                }
            }
            let (mu, _) = hermitian_eigen(&m, n);
            let mut acc = 0.0_f64;
            for p in 0..n { acc += (-mu[p] * (1.0 / (lam * lam))).exp(); }
            total += wi * acc;
        }
        // S = (1/I0)(1/2pi) int d(omega) G(omega) with I0 = Lam/(2 sqrt(pi))
        //   = (6/sqrt(pi)) * sum_i w_i G(omega_i),  quadrature on [-6 Lam, 6 Lam]
        (span / (2.0 * PI)) * total * (2.0 * PI.sqrt() / lam)
    };
    let sp = s_of(eps);
    let sm = s_of(-eps);
    let s0 = s_of(0.0);
    (sp - 2.0 * s0 + sm) / (eps * eps)
}

fn run_electric_audit() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.0 electric-sector audit (--electric-audit)");
    println!("  4D static operator D4 = Gamma4 (omega + eps Phi) + H_0, {{Gamma4,H_0}} = 0");
    println!("  exact omega integral -> Z_E^wave and the one-loop speed ratio c_EM^2 = Z_B/Z_E");
    println!("=========================================================================\n");

    // ---------------- G10b: small-cavity analytic vs finite difference ----------------
    {
        let small = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), 2.5, "E8 small");
        let ns = 4 * small.pos.len();
        let h0s = assemble_h(&small, None);
        let (evs, vecs_s) = hermitian_eigen(&h0s, ns);
        let k = Vec3::new(0.55, 0.0, 0.0);
        let phi: Vec<f64> = small.pos.iter().map(|p| {
            let r = p.norm();
            if r >= R_WIN { 0.0 } else { (PI * r / (2.0 * R_WIN)).cos().powi(2) * k.dot(*p).cos() }
        }).collect();
        let zeros = vec![0.0_f64; small.pos.len()];
        let (b, bg) = electric_matrices(&small, &vecs_s, &phi, &zeros);
        let lam = LAM_MAIN;
        let analytic = electric_s2(&b, &bg, &evs, ns, lam);
        // Phi^2 matrix in the eigenbasis (small n only)
        let mut phi2 = vec![Cpx::zero(); ns * ns];
        for p in 0..ns {
            for q in 0..ns {
                let mut s = Cpx::zero();
                for r in 0..ns { s = s.add(b[p * ns + r].mul(b[r * ns + q])); }
                phi2[p * ns + q] = s;
            }
        }
        // [debug] validate M(omega,eps) against the directly assembled D4^2
        {
            let w = 0.37_f64;
            let ep = 1.0e-3_f64;
            let mut d = vec![Cpx::zero(); ns * ns];
            for u in 0..small.pos.len() {
                for i in 0..4 {
                    for j in 0..4 {
                        let g = gamma4_entry(i, j);
                        // (omega + eps phi_u) is a scalar on the spinor index
                        d[(4 * u + i) * ns + (4 * u + j)] = d[(4 * u + i) * ns + (4 * u + j)]
                            .add(g.scale(w + ep * phi[u]));
                    }
                }
            }
            for i in 0..ns {
                for j in 0..ns { d[i * ns + j] = d[i * ns + j].add(h0s[i * ns + j]); }
            }
            // [debug] anticommutator {Gamma4, H0} in the spinor basis
            {
                let mut g4 = vec![Cpx::zero(); ns * ns];
                for u in 0..small.pos.len() {
                    for i in 0..4 {
                        for j in 0..4 { g4[(4 * u + i) * ns + (4 * u + j)] = gamma4_entry(i, j); }
                    }
                }
                let gh = matmul_cpx(&g4, &h0s, ns);
                let hg = matmul_cpx(&h0s, &g4, ns);
                let mut mx = 0.0_f64;
                for i in 0..ns * ns { mx = mx.max(gh[i].add(hg[i]).norm2().sqrt()); }
                println!("[G10d] max |{{Gamma4,H0}}| = {:.3e}", mx);
            }
            let d2 = matmul_cpx(&d, &d, ns);
            // M' = V^dag D4^2 V
            let y = matmul_cpx(&d2, &vecs_s, ns);
            let mut mp = vec![Cpx::zero(); ns * ns];
            for pp in 0..ns {
                for row in 0..ns {
                    let vc = vecs_s[row * ns + pp].conj();
                    if vc.re == 0.0 && vc.im == 0.0 { continue; }
                    for qq in 0..ns { mp[pp * ns + qq] = mp[pp * ns + qq].add(vc.mul(y[row * ns + qq])); }
                }
            }
            // M from the FD assembly
            let mut m = vec![Cpx::zero(); ns * ns];
            for pp in 0..ns {
                for qq in 0..ns {
                    let diag = if pp == qq { w * w + evs[pp] * evs[pp] } else { 0.0 };
                    m[pp * ns + qq] = Cpx::new(diag, 0.0)
                        .add(b[pp * ns + qq].scale(2.0 * ep * w))
                        .add(phi2[pp * ns + qq].scale(ep * ep))
                        .add(bg[pp * ns + qq].scale(ep * (evs[pp] + evs[qq])));
                }
            }
            let mut mx = 0.0_f64;
            for i in 0..ns * ns { mx = mx.max(mp[i].sub(m[i]).norm2().sqrt()); }
            println!("[G10d] max |V^dag D4^2 V - M| = {:.3e} (matrix element)", mx);
        }
        let gh = gauss_legendre(48);
        let mut fd_best = 0.0_f64;
        for &eps in &[1.0e-3_f64, 5.0e-4] {
            let fd = electric_fd_second(&evs, &b, &bg, &phi2, lam, eps, &gh);
            let rel = (fd - analytic).abs() / analytic.abs().max(1e-300);
            println!("[G10b] small cavity V = {}, eps = {:.1e}: S_E''_FD = {:+.8e}, analytic = {:+.8e}, rel = {:.3e} (threshold 1e-5)",
                     small.pos.len(), eps, fd, analytic, rel);
            fd_best = rel;
        }
        println!("[G10b] {}: rel = {:.3e} (threshold 1e-5)", if fd_best < 1e-5 { "PASS" } else { "FAILED" }, fd_best);
        if fd_best >= 1e-5 {
            println!("[G10b] the closed-form electric kernel does not reproduce the direct 4D finite");
            println!("[G10b] difference on the small cavity; the Z_E/Z_B scan is aborted rather than");
            println!("[G10b] reported, because the analytic coefficient is not yet verified.");
            return;
        }
        // packing check: Q(cos) + Q(sin) vs Q(cos + i sin)
        let mut asin = vec![0.0_f64; small.pos.len()];
        for (u, p) in small.pos.iter().enumerate() {
            let r = p.norm();
            if r < R_WIN { asin[u] = (PI * r / (2.0 * R_WIN)).cos().powi(2) * k.dot(*p).sin(); }
        }
        let (bc, bgc) = electric_matrices(&small, &vecs_s, &phi, &zeros);
        let (bs, bgs) = electric_matrices(&small, &vecs_s, &zeros, &asin);
        let (bp, bgp) = electric_matrices(&small, &vecs_s, &phi, &asin);
        let q_cos = electric_s2(&bc, &bgc, &evs, ns, lam);
        let q_sin = electric_s2(&bs, &bgs, &evs, ns, lam);
        let q_pack = electric_s2(&bp, &bgp, &evs, ns, lam);
        println!("[G10c] packing check: Q(cos)+Q(sin) = {:+.8e}, Q(cos+i sin) = {:+.8e}, rel = {:.3e}",
                 q_cos + q_sin, q_pack, ((q_cos + q_sin) - q_pack).abs() / (q_cos.abs() + q_sin.abs()).max(1e-300));
    }

    // ---------------- G10a: constant potential on the canonical E8 cavity ----------------
    let lams = [0.8_f64, 1.2, 1.5, 2.0];
    let dirs = fibonacci_directions(16);
    let dec = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let n = 4 * dec.pos.len();
    let h0 = assemble_h(&dec, None);
    let (ev, vec) = hermitian_eigen(&h0, n);
    {
        let ones = vec![1.0_f64; dec.pos.len()];
        let zeros = vec![0.0_f64; dec.pos.len()];
        let (b, bg) = electric_matrices(&dec, &vec, &ones, &zeros);
        let s = electric_s2(&b, &bg, &ev, n, 1.2);
        println!("\n[G10a] constant potential phi = 1: |S_E''| = {:.3e} (threshold < 1e-13)", s.abs());
        assert!(s.abs() < 1e-13, "G10a constant-potential zero mode failed: {:.3e}", s);
    }

    // ---------------- scan E8 and Z3 ----------------
    let dec_z = build_dec_complex(generate_cubic_points(R_BOX), R_INT, "Z3");
    let nz = 4 * dec_z.pos.len();
    let h0z = assemble_h(&dec_z, None);
    let (evz, vecz) = hermitian_eigen(&h0z, nz);

    for (tag, dd, evs, vecs, nn) in [
        ("E8", &dec, &ev, &vec, n),
        ("Z3", &dec_z, &evz, &vecz, nz),
    ] {
        let act = active_rows(dd);
        let nb = |k0: f64| -> f64 {
            let mut s = 0.0;
            for u in 0..dd.pos.len() {
                let w = window_w(dd.pos[u].norm(), R_WIN);
                s += dd.vol[u] * w * w;
            }
            s * k0 * k0
        };
        // window background for the magnetic sector (k0 = 0), all four Lambdas
        let bg_mag = window_background(dd, evs, vecs, &act, &lams);
        // electric k0 = 0 background
        let phi0: Vec<f64> = dd.pos.iter().map(|p| {
            let r = p.norm();
            if r >= R_WIN { 0.0 } else { (PI * r / (2.0 * R_WIN)).cos().powi(2) }
        }).collect();
        let zeros = vec![0.0_f64; dd.pos.len()];
        let (b0, bg0) = electric_matrices(dd, vecs, &phi0, &zeros);
        let se0: Vec<f64> = lams.iter().map(|&l| electric_s2(&b0, &bg0, evs, nn, l)).collect();
        println!("\n[electric] {}: V = {}, 4V = {}, dirs = {}, lams = {:?}", tag, dd.pos.len(), nn, dirs.len(), lams);
        for &k0 in &[0.35_f64, 0.55, 0.75] {
            let nbv = nb(k0);
            // magnetic sector: reuse the main scan
            let zb = scan_zym_win(dd, evs, vecs, &dirs, k0, &lams, &act, 8, Vec3::zero(), R_WIN);
            let mut ze = vec![vec![0.0_f64; lams.len()]; dirs.len()];
            for (di, &kh) in dirs.iter().enumerate() {
                let kv = kh.scale(k0);
                let mut pr = vec![0.0_f64; dd.pos.len()];
                let mut pi = vec![0.0_f64; dd.pos.len()];
                for (u, p) in dd.pos.iter().enumerate() {
                    let r = p.norm();
                    if r >= R_WIN { continue; }
                    let w = (PI * r / (2.0 * R_WIN)).cos().powi(2);
                    let ph = kv.dot(*p);
                    pr[u] = w * ph.cos();
                    pi[u] = w * ph.sin();
                }
                let (b, bgg) = electric_matrices(dd, vecs, &pr, &pi);
                for (li, &l) in lams.iter().enumerate() {
                    ze[di][li] = (electric_s2(&b, &bgg, evs, nn, l) - se0[li]) / nbv;
                }
            }
            for (li, &l) in lams.iter().enumerate() {
                let ve: Vec<f64> = ze.iter().map(|v| v[li]).collect();
                let vb: Vec<f64> = zb.iter().map(|v| v[li] - bg_mag[li] / nbv).collect();
                let (me, cve) = mean_cv(&ve);
                let (mb, cvb) = mean_cv(&vb);
                println!("[electric] {} k0 = {:.2}, Lam = {:.2}: Z_E = {:+.6e} (CV {:.3e}%), Z_B = {:+.6e} (CV {:.3e}%), c_EM^2 = Z_B/Z_E = {:.6}",
                         tag, k0, l, me, cve, mb, cvb, mb / me.max(1e-300));
            }
        }
    }
    println!("\n[electric-audit] complete, total {:.2}s", t_all.elapsed().as_secs_f64());
}

/// Off-origin high-k0 scaling of the spatial anisotropy (reviewer M2).
fn run_off_origin_highk() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.0 off-origin high-k0 audit (--off-origin-highk)");
    println!("  window centre x0 = (0.37, 0.53, 0.29), R_win = 3.00, Lam = 1.20, 8 directions");
    println!("=========================================================================\n");
    let e8 = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let z3 = build_dec_complex(generate_cubic_points(R_BOX), R_INT, "Z3");
    let n_e = 4 * e8.pos.len();
    let n_z = 4 * z3.pos.len();
    let h0e = assemble_h(&e8, None);
    let (eve, vece) = hermitian_eigen(&h0e, n_e);
    let h0z = assemble_h(&z3, None);
    let (evz, vecz) = hermitian_eigen(&h0z, n_z);
    let dirs = fibonacci_directions(8);
    let x0 = Vec3::new(0.37, 0.53, 0.29);
    let wr = 3.0_f64;
    let lam = [LAM_MAIN];
    let k0s = [0.35_f64, 0.55, 0.75, 1.0, 1.5, 2.0];
    for (tag, dec, ev, vec, act) in [
        ("E8", &e8, &eve, &vece, active_rows(&e8)),
        ("Z3", &z3, &evz, &vecz, active_rows(&z3)),
    ] {
        let bg = window_background_win(dec, ev, vec, &act, &lam, x0, wr);
        let mut cvs: Vec<f64> = Vec::new();
        for &k0 in &k0s {
            let z = scan_zym_win(dec, ev, vec, &dirs, k0, &lam, &act, 8, x0, wr);
            let nb = n_b_win(dec, k0, x0, wr);
            let vals: Vec<f64> = z.iter().map(|v| v[0] - bg[0] / nb).collect();
            let (m, cv) = mean_cv(&vals);
            println!("[offk] {} k0 = {:.2}: Z_B^wave = {:+.6e}, CV = {:.3e}%", tag, k0, m, cv);
            cvs.push(cv);
        }
        // log-log fit CV ~ k0^p over the six points
        let xs: Vec<f64> = k0s.iter().map(|x| x.ln()).collect();
        let ys: Vec<f64> = cvs.iter().map(|c| c.max(1e-300).ln()).collect();
        let m = xs.len() as f64;
        let sx: f64 = xs.iter().sum();
        let sy: f64 = ys.iter().sum();
        let sxx: f64 = xs.iter().map(|x| x * x).sum();
        let sxy: f64 = xs.iter().zip(ys.iter()).map(|(x, y)| x * y).sum();
        let p = (m * sxy - sx * sy) / (m * sxx - sx * sx);
        println!("[offk] {}: CV(k0) log-log slope p = {:.4}", tag, p);
    }
    println!("\n[offk] complete, {:.2}s", t_all.elapsed().as_secs_f64());
}

fn r2_sector_values(dec: &DecComplex, ev: &[f64], vec: &[Cpx], dir: Vec3, k0: f64) -> (f64, f64) {
    let act = active_rows(dec);
    let lam = [1.2_f64];
    let z = scan_zym_win(dec, ev, vec, &[dir], k0, &lam, &act, 8, Vec3::zero(), R_WIN);
    let bg = window_background_win(dec, ev, vec, &act, &lam, Vec3::zero(), R_WIN);
    let nb = n_b_win(dec, k0, Vec3::zero(), R_WIN);
    let zb = z[0][0] - bg[0] / nb;
    let zeros = vec![0.0_f64; dec.pos.len()];
    let mut pr = vec![0.0_f64; dec.pos.len()];
    let mut pi = vec![0.0_f64; dec.pos.len()];
    for (u, p) in dec.pos.iter().enumerate() {
        let r = p.norm();
        if r >= R_WIN { continue; }
        let w = (PI * r / (2.0 * R_WIN)).cos().powi(2);
        let ph = dir.scale(k0).dot(*p);
        pr[u] = w * ph.cos();
        pi[u] = w * ph.sin();
    }
    let (b, bgm) = electric_matrices(dec, vec, &pr, &pi);
    let n = 4 * dec.pos.len();
    let s_e = electric_s2(&b, &bgm, ev, n, 1.2);
    let phi0: Vec<f64> = dec.pos.iter().map(|p| {
        let r = p.norm();
        if r >= R_WIN { 0.0 } else { (PI * r / (2.0 * R_WIN)).cos().powi(2) }
    }).collect();
    let (b0, bg0) = electric_matrices(dec, vec, &phi0, &zeros);
    let se0 = electric_s2(&b0, &bg0, ev, n, 1.2);
    let ze = (s_e - se0) / nb;
    (zb, ze)
}

fn run_r2() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.1 R2 follow-up: R_int = 5.2 density-aligned two-point comparison");
    println!("  and the m0 sensitivity scan (stage0a: Z_B, Z_E (W2 window), Lambda = 1.20)");
    println!("=========================================================================\n");
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let k0 = 0.55_f64;
    let dec_e = build_dec_complex(generate_e8_h3_points(8.2, W_PERP), 5.2, "E8/H3 R=5.2");
    let dec_z = build_dec_complex(generate_cubic_points(8.2), 5.2, "Z3 R=5.2");
    println!("[r2] R_int = 5.2: E8 V_int = {}, Z3 V_int = {}", dec_e.pos.len(), dec_z.pos.len());
    let h0e = assemble_h(&dec_e, None);
    let (eve, vece) = hermitian_eigen(&h0e, 4 * dec_e.pos.len());
    let h0z = assemble_h(&dec_z, None);
    let (evz, vecz) = hermitian_eigen(&h0z, 4 * dec_z.pos.len());
    for (tag, dec, ev, vec) in [("E8", &dec_e, &eve, &vece), ("Z3", &dec_z, &evz, &vecz)] {
        let (zb, ze) = r2_sector_values(dec, ev, vec, dir, k0);
        println!("[r2] {} R_int=5.2: Z_B = {:+.6e}, Z_E = {:+.6e}, c_EM^2 = {:.6}", tag, zb, ze, zb / ze);
    }
    // m0 scan on the baseline cavity
    let dec = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    for &m0 in &[0.0_f64, 0.05, 0.20] {
        set_m0(m0);
        let h0 = assemble_h(&dec, None);
        let (ev, vec) = hermitian_eigen(&h0, 4 * dec.pos.len());
        let (zb, ze) = r2_sector_values(&dec, &ev, &vec, dir, k0);
        println!("[r2] m0 = {:.2}: Z_B = {:+.6e}, Z_E = {:+.6e}, c_EM^2 = {:.6}", m0, zb, ze, zb / ze);
    }
    set_m0(0.05);
    println!("\n[r2] complete, {:.2}s", t_all.elapsed().as_secs_f64());
}

fn e4_omega_half_cf(a: f64, lam: f64, cf: f64) -> Vec<(f64, f64)> {
    let w_max = (PI / a).min(cf * lam);
    let n_half = if a >= 0.40 { 8usize } else { 12usize };
    let dw = w_max / n_half as f64;
    (0..n_half).map(|j| ((j as f64 + 0.5) * dw, dw)).collect()
}

fn e4_parts(dec: &DecComplex, evecs: &[Cpx], pr: &[f64], pi: &[f64], n: usize) -> (Vec<Cpx>, Vec<Cpx>, Vec<Cpx>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let bp = e4_transform_packed(dec, evecs, pr, pi, n, 0);
    let bg = e4_transform_packed(dec, evecs, pr, pi, n, 1);
    let bb = e4_transform_packed(dec, evecs, pr, pi, n, 2);
    let d0 = e4_phi2_diag_packed(dec, evecs, pr, pi, n, 0);
    let dg = e4_phi2_diag_packed(dec, evecs, pr, pi, n, 1);
    let db = e4_phi2_diag_packed(dec, evecs, pr, pi, n, 2);
    (bp, bg, bb, d0, dg, db)
}

fn e4_eval_parts(evals: &[f64], parts: &(Vec<Cpx>, Vec<Cpx>, Vec<Cpx>, Vec<f64>, Vec<f64>, Vec<f64>), a: f64, w: f64, lam: f64) -> f64 {
    let n = evals.len();
    let s = (w * a).sin() / a;
    let c = (w * a).cos();
    let wp = RW * (w * a).sin();
    let wpp = RW * a * c;
    let spp = -a * (w * a).sin();
    let inv2 = 1.0 / (lam * lam);
    let (bp, bg, bb, d0, dg, db) = parts;
    let mut s2 = 0.0_f64;
    for m in 0..n {
        let half = (c * c + wp * wp + s * spp) * d0[m] + evals[m] * (spp * dg[m] + wpp * db[m]);
        s2 += -2.0 * inv2 * (-evals[m] * evals[m] * inv2).exp() * half;
    }
    let mut s1 = 0.0_f64;
    for m in 0..n {
        let row = m * n;
        for q in 0..n {
            let x = bp[row + q].scale(2.0 * s * c).add(bb[row + q].scale((evals[m] + evals[q]) * wp));
            let y = bg[row + q].scale((evals[m] + evals[q]) * c);
            s1 += k_lambda(evals[m], evals[q], lam) * (x.norm2() + y.norm2());
        }
    }
    (-s * s * inv2).exp() * (s2 + s1 * inv2)
}

fn exp2b_r1() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 R1 must-do 3: Exp 2B multi-observable audit at the tuned a_tau");
    println!("  Paper 5 cavity R_box = 7.5, R_int = 4.5, R_win = 3.8, m_0 = 0.05");
    println!("=========================================================================\n");
    set_m0(0.05);
    let lam0 = LAM_MAIN;
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let (e1, e2) = transverse_basis(dir);
    let wr = 3.80_f64;
    let dec_d = build_dec_complex(generate_e8_h3_points(7.5, W_PERP), 4.50, "E8/H3");
    let dec_z = build_dec_complex(generate_cubic_points(7.5), 4.50, "Z3");
    println!("[exp2b-r1] D6 V = {}, Z3 V = {}", dec_d.pos.len(), dec_z.pos.len());

    // (a) BZ clamp independence at a_tau = 0.01
    {
        let a = 0.01_f64;
        let k0 = 0.55_f64;
        let k = dir.scale(k0);
        let dec = &dec_d;
        let n = 4 * dec.pos.len();
        let nv = dec.pos.len();
        let h0 = assemble_h(dec, None);
        let act = active_rows(dec);
        let mut nb = 0.0_f64;
        for u in 0..nv { let w = window_w(dec.pos[u].norm(), wr); nb += dec.vol[u] * w * w; }
        nb *= k0 * k0;
        println!("\n[G-clamp] a_tau = 0.01, D6, k0 = 0.55:");
        for &cf in &[5.5_f64, 6.5, 7.5] {
            let grid = e4_omega_half_cf(a, lam0, cf);
            let mut zb = 0.0_f64;
            let mut ze = 0.0_f64;
            for (w, dw) in grid {
                let st = (w * a).sin() / a;
                let wt = RW * (1.0 - (w * a).cos()) / a;
                let hw = e4_h0_omega(&h0, n, nv, wt);
                let (evw, vecw) = hermitian_eigen(&hw, n);
                let darg = (-st * st / (lam0 * lam0)).exp();
                let (ac1, as1) = e4_field_packed(dec, e1, k, wr);
                let (ac2, as2) = e4_field_packed(dec, e2, k, wr);
                let t1 = packed_duhamel_terms(dec, &evw, &vecw, &ac1, &as1, &[lam0], &act, 1)[0].2;
                let t2 = packed_duhamel_terms(dec, &evw, &vecw, &ac2, &as2, &[lam0], &act, 1)[0].2;
                let z = vec![0.0_f64; dec.edges.len()];
                let b1 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e1, wr), &z, &[lam0], &act, 1)[0].2;
                let b2 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e2, wr), &z, &[lam0], &act, 1)[0].2;
                zb += 2.0 * dw * darg * (0.5 * (t1 + t2) - 0.5 * (b1 + b2)) / nb;
                let mut pr = vec![0.0_f64; nv];
                let mut pi = vec![0.0_f64; nv];
                for u in 0..nv {
                    let r = dec.pos[u].norm();
                    if r >= wr { continue; }
                    let wgt = (PI * r / (2.0 * wr)).cos().powi(2);
                    pr[u] = wgt * k.dot(dec.pos[u]).cos();
                    pi[u] = wgt * k.dot(dec.pos[u]).sin();
                }
                let parts = e4_parts(dec, &vecw, &pr, &pi, n);
                let sf = e4_eval_parts(&evw, &parts, a, w, lam0);
                let p0 = {
                    let mut p = vec![0.0_f64; nv];
                    for u in 0..nv {
                        let r = dec.pos[u].norm();
                        if r < wr { p[u] = (PI * r / (2.0 * wr)).cos().powi(2); }
                    }
                    p
                };
                let parts0 = e4_parts(dec, &vecw, &p0, &vec![0.0_f64; nv], n);
                let s0 = e4_eval_parts(&evw, &parts0, a, w, lam0);
                ze += 2.0 * dw * (sf - s0) / nb;
            }
            println!("[G-clamp] clamp = {:.1}*Lam: Z_B = {:+.8e}, Z_E = {:+.8e}, c_EM^2 = {:.10}", cf, zb, ze, zb / ze);
        }
    }

    // (b) multi-observable SO(4) test at fixed a_tau*
    for (tag, dec, a) in [("D6", &dec_d, 1.2591_f64), ("Z3", &dec_z, 1.1150_f64)] {
        let n = 4 * dec.pos.len();
        let nv = dec.pos.len();
        let h0 = assemble_h(dec, None);
        let act = active_rows(dec);
        let grid = e4_omega_half(a, lam0);
        let lams = [0.90_f64, 1.20, 1.50];
        let k0s = [0.35_f64, 0.55, 0.75];
        let mut acc = vec![(0.0_f64, 0.0_f64); lams.len() * k0s.len()];
        println!("\n[G-multiobs] {}: a_tau* = {:.4}, {} frequencies", tag, a, grid.len());
        for (w, dw) in grid {
            let st = (w * a).sin() / a;
            let wt = RW * (1.0 - (w * a).cos()) / a;
            let hw = e4_h0_omega(&h0, n, nv, wt);
            let (evw, vecw) = hermitian_eigen(&hw, n);
            let p0 = {
                let mut p = vec![0.0_f64; nv];
                for u in 0..nv {
                    let r = dec.pos[u].norm();
                    if r < wr { p[u] = (PI * r / (2.0 * wr)).cos().powi(2); }
                }
                p
            };
            let parts0 = e4_parts(dec, &vecw, &p0, &vec![0.0_f64; nv], n);
            for (li, &lamv) in lams.iter().enumerate() {
                let darg = (-st * st / (lamv * lamv)).exp();
                for (ki, &k0) in k0s.iter().enumerate() {
                    let idx = li * k0s.len() + ki;
                    let k = dir.scale(k0);
                    let mut nb = 0.0_f64;
                    for u in 0..nv { let ww = window_w(dec.pos[u].norm(), wr); nb += dec.vol[u] * ww * ww; }
                    nb *= k0 * k0;
                    let (ac1, as1) = e4_field_packed(dec, e1, k, wr);
                    let (ac2, as2) = e4_field_packed(dec, e2, k, wr);
                    let t1 = packed_duhamel_terms(dec, &evw, &vecw, &ac1, &as1, &[lamv], &act, 1)[0].2;
                    let t2 = packed_duhamel_terms(dec, &evw, &vecw, &ac2, &as2, &[lamv], &act, 1)[0].2;
                    let z = vec![0.0_f64; dec.edges.len()];
                    let b1 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e1, wr), &z, &[lamv], &act, 1)[0].2;
                    let b2 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e2, wr), &z, &[lamv], &act, 1)[0].2;
                    let zb = darg * (0.5 * (t1 + t2) - 0.5 * (b1 + b2)) / nb;
                    let mut pr = vec![0.0_f64; nv];
                    let mut pi = vec![0.0_f64; nv];
                    for u in 0..nv {
                        let r = dec.pos[u].norm();
                        if r >= wr { continue; }
                        let wgt = (PI * r / (2.0 * wr)).cos().powi(2);
                        pr[u] = wgt * k.dot(dec.pos[u]).cos();
                        pi[u] = wgt * k.dot(dec.pos[u]).sin();
                    }
                    let parts = e4_parts(dec, &vecw, &pr, &pi, n);
                    let sf = e4_eval_parts(&evw, &parts, a, w, lamv);
                    let s0 = e4_eval_parts(&evw, &parts0, a, w, lamv);
                    let ze = (sf - s0) / nb;
                    acc[idx].0 += 2.0 * dw * zb;
                    acc[idx].1 += 2.0 * dw * ze;
                }
            }
        }
        println!("[G-multiobs] {}: Lam    k0     Z_B            Z_E            c_EM^2", tag);
        for (li, &lamv) in lams.iter().enumerate() {
            for (ki, &k0) in k0s.iter().enumerate() {
                let (zb, ze) = acc[li * k0s.len() + ki];
                println!("[G-multiobs] {}: {:.2}   {:.2}   {:+.8e}  {:+.8e}  {:.8}", tag, lamv, k0, zb, ze, zb / ze);
            }
        }
    }
    println!("\n[exp2b-r1] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

fn main() {
    if std::env::args().any(|a| a == "--exp2b-r1") {
        exp2b_r1();
        return;
    }
    if std::env::args().any(|a| a == "--exp2b-v2") {
        exp2b_v2();
        return;
    }
    if std::env::args().any(|a| a == "--exp2b") {
        exp2b();
        return;
    }
    if std::env::args().any(|a| a == "--r2") {
        run_r2();
        return;
    }
    if std::env::args().any(|a| a == "--off-origin-highk") {
        run_off_origin_highk();
        return;
    }
    if std::env::args().any(|a| a == "--electric-audit") {
        run_electric_audit();
        return;
    }
    if std::env::args().any(|a| a == "--geom-audit") {
        run_geom_audit();
        return;
    }
    if std::env::args().any(|a| a == "--ergodicity") {
        run_ergodicity();
        return;
    }
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 Stage 0a -- spectral-action smoke test: one diagonalisation, three payoffs");
    println!("  canonical E8->H3: w_perp = {:.2}, R_box = {:.2}, R_int = {:.2}", W_PERP, R_BOX, R_INT);
    println!("  equal-density Z^3 control: integer lattice (density 1), same R_box / R_int");
    println!("  r_W = {:.2}, m_0 = {:.2}; kinetic term carries star1_uv (DEC dual 1-form)", RW, M0);
    println!("=========================================================================\n");

    // ---------------- E8 -> H3 ----------------
    let t0 = Instant::now();
    let pts = generate_e8_h3_points(R_BOX, W_PERP);
    println!("[geom] E8->H3 ambient point set: {} points, generated in {:.2}s", pts.len(), t0.elapsed().as_secs_f64());
    let t1 = Instant::now();
    let e8 = build_dec_complex(pts, R_INT, "E8/H3");
    println!("[geom] E8 DEC built in {:.2}s", t1.elapsed().as_secs_f64());
    print_geometry_stats(&e8);
    println!("[gate G1] E8 Voronoi divergence closure = {:.3e} (threshold < 1e-14)", e8.div_err);
    assert!(e8.div_err < 1e-14, "E8 Voronoi divergence closure failed: {:.3e}", e8.div_err);
    assert_eq!(e8.pos.len(), 303, "unexpected E8 interior vertex count");
    assert_eq!(4 * e8.pos.len(), 1212, "unexpected E8 operator dimension");

    // ---------------- Z^3 equal-density control ----------------
    let t2 = Instant::now();
    let pts_z = generate_cubic_points(R_BOX);
    println!("\n[geom] Z^3 ambient point set: {} points, generated in {:.2}s", pts_z.len(), t2.elapsed().as_secs_f64());
    let z3 = build_dec_complex(pts_z, R_INT, "Z3");
    print_geometry_stats(&z3);
    println!("[gate G1] Z3 Voronoi divergence closure = {:.3e} (threshold < 1e-14)", z3.div_err);
    assert!(z3.div_err < 1e-14, "Z3 Voronoi divergence closure failed: {:.3e}", z3.div_err);
    assert_eq!(z3.pos.len(), 389, "unexpected Z3 interior vertex count");
    let vol_dev = z3.vol.iter().map(|v| (v - 1.0).abs()).fold(0.0_f64, f64::max);
    let s1_dev = z3.star1.iter().map(|s| (s - 1.0).abs()).fold(0.0_f64, f64::max);
    println!("[gate] Z3 exact unit cells: max |star0 - 1| = {:.3e}, max |star1 - 1| = {:.3e} (threshold < 1e-12)", vol_dev, s1_dev);
    assert!(vol_dev < 1e-12 && s1_dev < 1e-12, "Z3 DEC weights deviate from the analytic unit cube");

    // ---------------- operator assembly ----------------
    let t3 = Instant::now();
    let h0 = assemble_h(&e8, None);
    let n_e8 = 4 * e8.pos.len();
    let (herr, habs) = hermiticity_error(&h0, n_e8);
    println!("\n[gate G2] E8 H_0 assembled {} x {} in {:.2}s", n_e8, n_e8, t3.elapsed().as_secs_f64());
    println!("[gate G2] E8 Hermiticity: max |H - H^dag| = {:.3e} (rel {:.3e}), threshold 1e-14", herr, herr / habs);
    assert!(herr < 1e-14, "E8 Hermiticity failed: {:.3e}", herr);

    let t4 = Instant::now();
    let h0z = assemble_h(&z3, None);
    let n_z = 4 * z3.pos.len();
    let (herr_z, habs_z) = hermiticity_error(&h0z, n_z);
    println!("\n[gate G2] Z3 H_0 assembled {} x {} in {:.2}s", n_z, n_z, t4.elapsed().as_secs_f64());
    println!("[gate G2] Z3 Hermiticity: max |H - H^dag| = {:.3e} (rel {:.3e}), threshold 1e-14", herr_z, herr_z / habs_z);
    assert!(herr_z < 1e-14, "Z3 Hermiticity failed: {:.3e}", herr_z);

    // ---------------- exact U(1) covariance ----------------
    let t5 = Instant::now();
    let (gc_err, gc_abs) = gauge_covariance_error(&e8);
    println!("\n[gate G3] E8 exact U(1) covariance (random gauge orbit): max |H[U^g] - G H[1] G^dag| = {:.3e} (rel {:.3e}) in {:.2}s, threshold 1e-13",
             gc_err, gc_err / gc_abs, t5.elapsed().as_secs_f64());
    assert!(gc_err / gc_abs < 1e-13, "E8 U(1) covariance failed: rel {:.3e}", gc_err / gc_abs);
    let (gc_err_z, gc_abs_z) = gauge_covariance_error(&z3);
    println!("[gate G3] Z3 exact U(1) covariance: max |H[U^g] - G H[1] G^dag| = {:.3e} (rel {:.3e}), threshold 1e-13",
             gc_err_z, gc_err_z / gc_abs_z);
    assert!(gc_err_z / gc_abs_z < 1e-13, "Z3 U(1) covariance failed");

    // ---------------- periodic-torus calibration ----------------
    let t6 = Instant::now();
    let tor = torus_plane_wave_residual(4);
    println!("\n[gate G4] periodic Z3 torus (n = 4, 256 sites) Bloch plane-wave residual = {:.3e} in {:.2}s, threshold 1e-13",
             tor, t6.elapsed().as_secs_f64());
    println!("[gate G4] this validates the 4x4 spinor algebra, the hopping signs and the Wilson term");
    assert!(tor < 1e-13, "torus plane-wave calibration failed: {:.3e}", tor);

    // ---------------- step 2: complex Hermitian eigendecomposition ----------------
    // [S2a] the periodic torus has an analytic spectrum, so it calibrates the solver
    let t7 = Instant::now();
    let h_tor = torus_dense(4, None);
    let n_tor = 4 * 4 * 4 * 4;
    let (ev_tor, vec_tor) = hermitian_eigen(&h_tor, n_tor);
    let res_tor = eigen_residual(&h_tor, &ev_tor, &vec_tor, n_tor);
    let orth_tor = orthonormality_error(&vec_tor, n_tor);
    let ana = torus_analytic_spectrum(4);
    let mut max_dev = 0.0_f64;
    for i in 0..n_tor { max_dev = max_dev.max((ev_tor[i] - ana[i]).abs()); }
    println!("\n[step 2] torus 256x256 calibration: residual = {:.3e}, orthonormality = {:.3e}, max |lambda - analytic| = {:.3e} ({:.2}s)",
             res_tor, orth_tor, max_dev, t7.elapsed().as_secs_f64());
    assert!(res_tor < 1e-13, "torus eigen residual failed: {:.3e}", res_tor);
    assert!(orth_tor < 1e-13, "torus eigen orthonormality failed: {:.3e}", orth_tor);
    assert!(max_dev < 1e-12, "torus spectrum deviates from the analytic Bloch spectrum: {:.3e}", max_dev);

    // [S2b] the canonical E8 operator, one full diagonalisation
    let t8 = Instant::now();
    let (ev, vec) = hermitian_eigen(&h0, n_e8);
    let res = eigen_residual(&h0, &ev, &vec, n_e8);
    let orth = orthonormality_error(&vec, n_e8);
    println!("\n[step 2] E8 H_0 eigendecomposition ({} x {}) in {:.2}s", n_e8, n_e8, t8.elapsed().as_secs_f64());
    println!("[step 2] residual ||H V - V diag(lambda)||_F / ||H||_F = {:.3e} (threshold 1e-13)", res);
    println!("[step 2] orthonormality ||V^dag V - 1||_max = {:.3e} (threshold 1e-13)", orth);
    assert!(res < 1e-13, "E8 eigenpair residual failed: {:.3e}", res);
    assert!(orth < 1e-13, "E8 eigenvector orthonormality failed: {:.3e}", orth);
    let lam_min = ev[0];
    let lam_max = ev[n_e8 - 1];
    let min_abs = ev.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min);
    let n_small = ev.iter().filter(|x| x.abs() < 0.1).count();
    println!("[step 2] spectrum: lambda_min = {:.6}, lambda_max = {:.6}, min |lambda| = {:.6}, #|lambda| < 0.1 = {}",
             lam_min, lam_max, min_abs, n_small);
    println!("[step 2] 8 smallest |lambda|: {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}",
             ev[n_e8 / 2 - 8], ev[n_e8 / 2 - 7], ev[n_e8 / 2 - 6], ev[n_e8 / 2 - 5],
             ev[n_e8 / 2 + 3], ev[n_e8 / 2 + 4], ev[n_e8 / 2 + 5], ev[n_e8 / 2 + 6]);

    // ---------------- step 3: Duhamel second variation ----------------
    let t9 = Instant::now();
    let field_g = pure_gauge_field(&e8, 0x5EED_0A5A_0000_0002);
    let (g1, g2, gs) = duhamel_s2(&e8, &ev, &vec, &field_g, LAM_MAIN);
    println!("\n[step 3] exact Duhamel second variation (Lam = {:.2})", LAM_MAIN);
    println!("[gate G5] pure-gauge field: H_2 term = {:+.6e}, H_1 term = {:+.6e}, S'' = {:+.3e}", g1, g2, gs);
    println!("[gate G5] |S''| / (|H_2 term| + |H_1 term|) = {:.3e}; absolute threshold 1e-12 ({:.2}s)",
             gs.abs() / (g1.abs() + g2.abs()).max(1e-300), t9.elapsed().as_secs_f64());
    assert!(gs.abs() < 1e-12, "pure-gauge S'' failed: {:.3e}", gs);

    // self-check B: finite-difference second derivative on a small cavity
    let t10 = Instant::now();
    let small = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), 2.5, "E8 small");
    let n_small = 4 * small.pos.len();
    let h_small = assemble_h(&small, None);
    let (ev_s, vec_s) = hermitian_eigen(&h_small, n_small);
    let eps_hat = Vec3::new(1.0, 1.0, 1.0).unit();
    let field_s = plane_wave_field(&small, eps_hat, Vec3::new(0.55, 0.0, 0.0));
    let mut fmax = 0.0_f64;
    for &a in &field_s { fmax = fmax.max(a.abs()); }
    let (s1, s2, s2_small) = duhamel_s2(&small, &ev_s, &vec_s, &field_s, LAM_MAIN);
    let _ = (s1, s2);
    let s0: f64 = ev_s.iter().map(|&x| f_val(x, LAM_MAIN)).sum();
    println!("\n[gate G6] small cavity: V_int = {}, 4V = {}, max |A_uv| = {:.4}, S'' = {:+.8e} ({:.2}s)",
             small.pos.len(), n_small, fmax, s2_small, t10.elapsed().as_secs_f64());
    for &eps in &[1.0e-3_f64, 5.0e-4] {
        let sp = tr_f_dressed(&small, &field_s, eps, LAM_MAIN);
        let sm = tr_f_dressed(&small, &field_s, -eps, LAM_MAIN);
        let fd = (sp - 2.0 * s0 + sm) / (eps * eps);
        let rel = (fd - s2_small).abs() / s2_small.abs().max(1e-300);
        println!("[gate G6] finite difference eps = {:.1e}: S''_FD = {:+.8e}, S''_Duhamel = {:+.8e}, rel diff = {:.3e} (threshold 1e-4)",
                 eps, fd, s2_small, rel);
        assert!(rel < 1e-4, "finite-difference cross-check failed at eps = {:.1e}: rel {:.3e}", eps, rel);
    }

    // ---------------- packed-transform equivalence (carbon trick 1) ----------------
    let (e1s, _e2s) = transverse_basis(Vec3::new(1.0, 1.0, 1.0).unit());
    let small_k = Vec3::new(0.55, 0.0, 0.0);
    let mut ac = vec![0.0_f64; small.edges.len()];
    let mut asn = vec![0.0_f64; small.edges.len()];
    for (eid, &(u, v)) in small.edges.iter().enumerate() {
        let xm = small.pos[u].add(small.pos[v]).scale(0.5);
        let r = xm.norm();
        if r >= R_WIN { continue; }
        let w = (PI * r / (2.0 * R_WIN)).cos().powi(2);
        let d = small.pos[v].sub(small.pos[u]);
        let amp = w * e1s.dot(d);
        let ph = small_k.dot(xm);
        ac[eid] = amp * ph.cos();
        asn[eid] = amp * ph.sin();
    }
    let lams3 = [0.8_f64, 1.2, 1.5];
    let act_s = active_rows(&small);
    let all_s: Vec<usize> = (0..n_small).collect();
    let pk_full = packed_duhamel_terms(&small, &ev_s, &vec_s, &ac, &asn, &lams3, &all_s, 4);
    let pk_act = packed_duhamel_terms(&small, &ev_s, &vec_s, &ac, &asn, &lams3, &act_s, 4);
    let (_, _, c_tot) = duhamel_s2(&small, &ev_s, &vec_s, &ac, 1.2);
    let (_, _, s_tot) = duhamel_s2(&small, &ev_s, &vec_s, &asn, 1.2);
    let split = c_tot + s_tot;
    let packed12 = pk_full[1].2;
    let rel_pack = (packed12 - split).abs() / split.abs().max(1e-300);
    let rel_act = (pk_act[1].2 - pk_full[1].2).abs() / pk_full[1].2.abs().max(1e-300);
    println!("\n[gate G7] packed cos+i sin transform vs separate phases: S''_packed = {:+.8e}, S''_cos+sin = {:+.8e}, rel = {:.3e} (threshold 1e-12)",
             packed12, split, rel_pack);
    println!("[gate G7] active-row restriction vs full contraction (V_act = {}/{}): rel = {:.3e} (threshold 1e-12)",
             act_s.len(), small.pos.len(), rel_act);
    assert!(rel_pack < 1e-12, "packed transform equivalence failed: {:.3e}", rel_pack);
    assert!(rel_act < 1e-12, "active-row restriction changed the result: {:.3e}", rel_act);


    // ---------------- step 5: Z_YM direction scan ----------------
    let act_e8 = active_rows(&e8);
    // Direction budget: the default fits well below one minute on this machine.
    // P5_NMAIN=64 P5_NSIDE=24 reproduces the full Stage-0a work-order schedule
    // (about three minutes, pure f64, exact Duhamel).
    let n_main: usize = std::env::var("P5_NMAIN").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let n_side: usize = std::env::var("P5_NSIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let lmax = if n_main >= 28 { 6usize } else { 4usize };
    println!("
[conf] direction budget: n_main = {}, n_side = {}, harmonic basis l_max = {} (full work order: {} main)", n_main, n_side, lmax, N_DIR);
    let dirs_main = fibonacci_directions(n_main);
    let dirs_side = fibonacci_directions(n_side);
    let t9b = Instant::now();
    let z_e8_55 = scan_zym(&e8, &ev, &vec, &dirs_main, K0_SET[1], &lams3, &act_e8, 8);
    let z_e8_35 = scan_zym(&e8, &ev, &vec, &dirs_side, K0_SET[0], &lams3, &act_e8, 8);
    let z_e8_75 = scan_zym(&e8, &ev, &vec, &dirs_side, K0_SET[2], &lams3, &act_e8, 8);
    println!("\n[scan] E8: {} dirs at k0 = 0.55, {} dirs at 0.35 and 0.75, total {:.1}s",
             n_main, n_side, t9b.elapsed().as_secs_f64());
    println!("[scan] per-direction cost (E8, 2 polarisations, 3 Lambda) = {:.3}s",
             t9b.elapsed().as_secs_f64() / (n_main + 2 * n_side) as f64);

    // Z3: one full diagonalisation, then the same scan
    let t9c = Instant::now();
    let (evz, vecz) = hermitian_eigen(&h0z, n_z);
    let res_z = eigen_residual(&h0z, &evz, &vecz, n_z);
    let orth_z = orthonormality_error(&vecz, n_z);
    println!("[scan] Z3 eigendecomposition {} x {} in {:.2}s: residual = {:.3e}, orthonormality = {:.3e}",
             n_z, n_z, t9c.elapsed().as_secs_f64(), res_z, orth_z);
    assert!(res_z < 1e-13, "Z3 eigen residual failed: {:.3e}", res_z);
    assert!(orth_z < 1e-13, "Z3 orthonormality failed: {:.3e}", orth_z);
    let act_z = active_rows(&z3);
    let z_z3_55 = scan_zym(&z3, &evz, &vecz, &dirs_main, K0_SET[1], &lams3, &act_z, 8);
    let z_z3_35 = scan_zym(&z3, &evz, &vecz, &dirs_side, K0_SET[0], &lams3, &act_z, 8);
    let z_z3_75 = scan_zym(&z3, &evz, &vecz, &dirs_side, K0_SET[2], &lams3, &act_z, 8);
    println!("[scan] Z3: same schedule in {:.1}s", t9c.elapsed().as_secs_f64());

    // [gate G9] point-group orbit invariance of Z_YM
    let k_gen = Vec3::new(0.37, 0.61, 0.70).unit();
    let mut orbit: Vec<Vec3> = vec![k_gen];
    for m in 1..5 {
        let r = rodrigues(Vec3::new(0.0, 1.0, PHI), 2.0 * PI * m as f64 / 5.0);
        orbit.push(apply_rot(&r, k_gen));
    }
    for m in 1..3 {
        let r = rodrigues(Vec3::new(1.0, 1.0, 1.0), 2.0 * PI * m as f64 / 3.0);
        orbit.push(apply_rot(&r, k_gen));
    }
    let lam_one = [LAM_MAIN];
    let zoe = scan_zym(&e8, &ev, &vec, &orbit, 0.55, &lam_one, &act_e8, 8);
    let zoo = scan_zym(&z3, &evz, &vecz, &orbit, 0.55, &lam_one, &act_z, 8);
    let base_e = zoe[0][0];
    let base_z = zoo[0][0];
    let mut dev_e = 0.0_f64;
    let mut dev_z = 0.0_f64;
    for i in 0..orbit.len() {
        dev_e = dev_e.max((zoe[i][0] - base_e).abs() / base_e.abs());
        dev_z = dev_z.max((zoo[i][0] - base_z).abs() / base_z.abs());
    }
    println!("\n[gate G9] I_h orbit check ({} directions generated from one generic k):", orbit.len());
    println!("[gate G9]   E8 (exact I_h lattice): max relative deviation of Z_YM = {:.3e} (threshold 1e-12)", dev_e);
    println!("[gate G9]   Z3 (O_h lattice, same I_h rotations): {:.3e} (expected symmetry breaking)", dev_z);
    assert!(dev_e < 1e-12, "E8 I_h orbit invariance failed: {:.3e}", dev_e);

    // ---------------- step 6: statistics and harmonics ----------------
    let nb_ols = if lmax <= 4 { 15usize } else { 28 };
    let ols_ok = n_main > 2 * nb_ols;
    println!("\n[harm] direct estimator and {}-function OLS (f = Z_YM/mean - 1); OLS requires n_main > {} (have {})",
             nb_ols, 2 * nb_ols, n_main);
    for li in 0..3 {
        let lam = lams3[li];
        let ve: Vec<f64> = z_e8_55.iter().map(|v| v[li]).collect();
        let vz: Vec<f64> = z_z3_55.iter().map(|v| v[li]).collect();
        let (me, cve) = mean_cv(&ve);
        let (mz, cvz) = mean_cv(&vz);
        let fe: Vec<f64> = ve.iter().map(|x| x / me - 1.0).collect();
        let fz: Vec<f64> = vz.iter().map(|x| x / mz - 1.0).collect();
        let ae = ylm_estimator(&fe, &dirs_main);
        let az = ylm_estimator(&fz, &dirs_main);
        let (oe, ce, re, are) = ylm_ols(&fe, &dirs_main, lmax);
        let (oz, cz, rz, arz) = ylm_ols(&fz, &dirs_main, lmax);
        println!("[harm] Lambda = {:.2}", lam);
        let (oe_s, oz_s) = if ols_ok {
            (format!("{:.2e} {:.2e} {:.2e}", oe[0], oe[1], oe[2]), format!("{:.2e} {:.2e} {:.2e}", oz[0], oz[1], oz[2]))
        } else {
            ("n/a (underdetermined)".to_string(), "n/a (underdetermined)".to_string())
        };
        println!("[harm]   E8: mean = {:+.6e}, CV = {:.3e}% ; A_est(2,4,6) = {:.2e} {:.2e} {:.2e} ; A_OLS = {} (rcond {:.2e}, cond {:.2e}, rel_resid {:.1e}, abs_resid {:.1e})",
                 me, cve, ae[0], ae[1], ae[2], oe_s, ce, 1.0 / ce.max(1e-300), re, are);
        println!("[harm]   Z3: mean = {:+.6e}, CV = {:.3e}% ; A_est(2,4,6) = {:.2e} {:.2e} {:.2e} ; A_OLS = {} (rcond {:.2e}, cond {:.2e}, rel_resid {:.1e}, abs_resid {:.1e})",
                 mz, cvz, az[0], az[1], az[2], oz_s, cz, 1.0 / cz.max(1e-300), rz, arz);
    }

    // null-floor calibration of the estimator on the same direction set
    {
        let f1 = vec![1.0_f64; n_main];
        let a1 = ylm_estimator(&f1, &dirs_main);
        let phi = 1.6180339887498948482_f64;
        let ico = [
            Vec3::new(0.0, 1.0, phi), Vec3::new(0.0, 1.0, -phi), Vec3::new(0.0, -1.0, phi), Vec3::new(0.0, -1.0, -phi),
            Vec3::new(1.0, phi, 0.0), Vec3::new(1.0, -phi, 0.0), Vec3::new(-1.0, phi, 0.0), Vec3::new(-1.0, -phi, 0.0),
            Vec3::new(phi, 0.0, 1.0), Vec3::new(-phi, 0.0, 1.0), Vec3::new(phi, 0.0, -1.0), Vec3::new(-phi, 0.0, -1.0),
        ];
        let f6: Vec<f64> = dirs_main.iter().map(|d| ico.iter().map(|v| v.dot(*d).powi(6)).sum()).collect();
        let m6 = f6.iter().sum::<f64>() / n_main as f64;
        let f6z: Vec<f64> = f6.iter().map(|x| x / m6 - 1.0).collect();
        let a6 = ylm_estimator(&f6z, &dirs_main);
        let (o6, _, _, _) = ylm_ols(&f6z, &dirs_main, lmax);
        let f4: Vec<f64> = dirs_main.iter().map(|d| d.x.powi(4) + d.y.powi(4) + d.z.powi(4) - 0.6).collect();
        let a4 = ylm_estimator(&f4, &dirs_main);
        let (o4, _, _, _) = ylm_ols(&f4, &dirs_main, lmax);
        println!("[harm] null-floor calibration with {} directions:", n_main);
        println!("[harm]   f = const: A_est = {:.2e} {:.2e} {:.2e}", a1[0], a1[1], a1[2]);
        let _ = (o6, o4);
        println!("[harm]   I_h l=6 synthetic: A_est = {:.2e} {:.2e} {:.2e}", a6[0], a6[1], a6[2]);
        println!("[harm]   O_h l=4 synthetic: A_est = {:.2e} {:.2e} {:.2e}", a4[0], a4[1], a4[2]);
    }

    // k0 dependence, with the k0 = 0 window-curl background removed
    let bg_e8 = window_background(&e8, &ev, &vec, &act_e8, &lams3);
    let bg_z3 = window_background(&z3, &evz, &vecz, &act_z, &lams3);
    println!("[bg] k0 = 0 window-curl background (B_win = grad W x eps is not pure gauge):");
    println!("[bg]   E8: S''_0(Lam=0.8,1.2,1.5) = {:+.6e} {:+.6e} {:+.6e}", bg_e8[0], bg_e8[1], bg_e8[2]);
    println!("[bg]   Z3: S''_0(Lam=0.8,1.2,1.5) = {:+.6e} {:+.6e} {:+.6e}", bg_z3[0], bg_z3[1], bg_z3[2]);
    println!("[harm] k0 dependence (Lambda = 1.2), raw and background-subtracted:");
    print_k0_row("E8", &e8, &z_e8_35, K0_SET[0], bg_e8[1], 1);
    print_k0_row("E8", &e8, &z_e8_55, K0_SET[1], bg_e8[1], 1);
    print_k0_row("E8", &e8, &z_e8_75, K0_SET[2], bg_e8[1], 1);
    print_k0_row("Z3", &z3, &z_z3_35, K0_SET[0], bg_z3[1], 1);
    print_k0_row("Z3", &z3, &z_z3_55, K0_SET[1], bg_z3[1], 1);
    print_k0_row("Z3", &z3, &z_z3_75, K0_SET[2], bg_z3[1], 1);
    {
        let ve: Vec<f64> = z_e8_55.iter().map(|v| v[1]).collect();
        let vz: Vec<f64> = z_z3_55.iter().map(|v| v[1]).collect();
        let (me, cve) = mean_cv(&ve);
        let (mz, cvz) = mean_cv(&vz);
        let fe: Vec<f64> = ve.iter().map(|x| x / me - 1.0).collect();
        let fz: Vec<f64> = vz.iter().map(|x| x / mz - 1.0).collect();
        let ae = ylm_estimator(&fe, &dirs_main);
        let az = ylm_estimator(&fz, &dirs_main);
        println!("[harm]   CV ratio Z3/E8 = {:.3e}", cvz / cve.max(1e-300));
        println!("[harm]   A_4 ratio Z3/E8 = {:.3e} (estimator), Z3 A_4 = {:.3e}", az[1] / ae[1].max(1e-300), az[1]);
        println!("[harm]   note: with {} directions the estimator floor must be read off the null-floor table above", n_main);
    }

    // ---------------- step 7: 3D fermion area law ----------------
    let t15 = Instant::now();
    let c_mat = negative_sea_projector(&ev, &vec, n_e8);
    let obs = [
        Vec3::new(0.31, 0.23, 0.17), Vec3::new(-0.27, 0.34, -0.19), Vec3::new(0.19, -0.29, 0.31),
        Vec3::new(-0.33, -0.21, -0.15), Vec3::new(0.41, -0.12, -0.28), Vec3::new(-0.14, 0.39, 0.26),
        Vec3::new(0.24, 0.31, -0.33), Vec3::new(-0.36, -0.32, 0.11),
    ];
    let radii = AREA_RADII;
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    println!("\n[area] Dirac-sea entanglement entropy, 8 non-origin observers");
    for &r in &radii {
        let mut s_sum = 0.0_f64;
        let mut cnt = 0usize;
        let mut ns_sum = 0.0_f64;
        for &c in &obs {
            if let Some((s, ns)) = region_entropy(&e8, &c_mat, c, r) {
                s_sum += s;
                ns_sum += ns as f64;
                cnt += 1;
            }
        }
        if cnt == 0 { continue; }
        let sm = s_sum / cnt as f64;
        let area = 4.0 * PI * r * r;
        xs.push(area);
        ys.push(sm);
        println!("[area] R = {:.1}: <S> = {:.6e}, <sites> = {:.1}, S/(4 pi R^2) = {:.6e} ({} observers)",
                 r, sm, ns_sum / cnt as f64, sm / area, cnt);
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..xs.len() { num += xs[i] * ys[i]; den += xs[i] * xs[i]; }
    let alpha_dirac = num / den.max(1e-300);
    let alpha_half = alpha_dirac / 4.0;
    println!("[area] E8: alpha_Dirac = {:.6e}; alpha_1/2 = alpha_Dirac/4 = {:.6e}", alpha_dirac, alpha_half);

    // Z3 control with exactly the same observables
    let c_mat_z = negative_sea_projector(&evz, &vecz, n_z);
    let mut xz: Vec<f64> = Vec::new();
    let mut yz: Vec<f64> = Vec::new();
    println!("[area] Z3 control:");
    for &r in &radii {
        let mut s_sum = 0.0_f64;
        let mut ns_sum = 0.0_f64;
        let mut cnt = 0usize;
        for &c in &obs {
            if let Some((s, ns)) = region_entropy(&z3, &c_mat_z, c, r) {
                s_sum += s;
                ns_sum += ns as f64;
                cnt += 1;
            }
        }
        if cnt == 0 { continue; }
        let sm = s_sum / cnt as f64;
        let area = 4.0 * PI * r * r;
        xz.push(area);
        yz.push(sm);
        println!("[area]   Z3 R = {:.1}: <S> = {:.6e}, <sites> = {:.1}, S/(4 pi R^2) = {:.6e}",
                 r, sm, ns_sum / cnt as f64, sm / area);
    }
    let mut nz = 0.0_f64;
    let mut dz = 0.0_f64;
    for i in 0..xz.len() { nz += xz[i] * yz[i]; dz += xz[i] * xz[i]; }
    let alpha_dirac_z = nz / dz.max(1e-300);
    let alpha_half_z = alpha_dirac_z / 4.0;
    println!("[area] Z3: alpha_Dirac = {:.6e}; alpha_1/2 = {:.6e}", alpha_dirac_z, alpha_half_z);

    // dimensionless area coefficient: S = alpha (A / a_eff^2)
    let a_eff_e8 = (e8.vol.iter().sum::<f64>() / e8.vol.len() as f64).powf(1.0 / 3.0);
    let a_eff_z = 1.0_f64;
    let alpha_half_eff_e8 = alpha_half * a_eff_e8 * a_eff_e8;
    let alpha_half_eff_z = alpha_half_z * a_eff_z * a_eff_z;
    let eta_wd = alpha_half_eff_e8 / 0.02694;
    // Paper 3B Eq. (3): kappa_SM = 2 sqrt(alpha_0^(D6) (4 + 90 eta_1/2 + 24 eta_1)),
    // with 4 Higgs scalars, 90 fermionic and 24 gauge-boson degrees of freedom.
    let kappa_wd = 2.0 * (0.02694 * (4.0 + 90.0 * eta_wd + 24.0)).sqrt();
    let eta1_scheme_c = 0.4489_f64;
    let kappa_wd_c = 2.0 * (0.02694 * (4.0 + 90.0 * eta_wd + 24.0 * eta1_scheme_c)).sqrt();
    println!("[area] a_eff: E8 = {:.6} (a_eff^2 = {:.6}), Z3 = {:.6}", a_eff_e8, a_eff_e8 * a_eff_e8, a_eff_z);
    println!("[area] E8: alpha_1/2_raw = {:.6e}, alpha_1/2_eff = {:.6e}", alpha_half, alpha_half_eff_e8);
    println!("[area] Z3: alpha_1/2_raw = {:.6e}, alpha_1/2_eff = {:.6e}", alpha_half_z, alpha_half_eff_z);
    println!("[area] ratio alpha_1/2_eff(E8)/alpha_1/2_eff(Z3) = {:.6}",
             alpha_half_eff_e8 / alpha_half_eff_z.max(1e-300));
    println!("[area] eta_1/2^WD = alpha_1/2_eff / 0.02694 = {:.6}", eta_wd);
    println!("[area] kappa_SM^WD = 2 sqrt(0.02694 (4 + 90 eta_1/2 + 24)) = {:.6} l_P", kappa_wd);
    println!("[area] kappa_SM^WD+C (Scheme C eta_1 = {:.4}) = {:.6} l_P", eta1_scheme_c, kappa_wd_c);
    println!("[area] timing {:.1}s", t15.elapsed().as_secs_f64());

    // ---------------- optional reviewer checks (--off-origin) ----------------
    if std::env::args().any(|a| a == "--off-origin") {
        println!("\n[off-origin] optional reviewer checks (flag --off-origin)");
        let dirs16 = fibonacci_directions(16);
        // (a) Lambda = 2.0 zero-crossing check at the origin
        let lam20 = [2.0_f64];
        let z20e = scan_zym(&e8, &ev, &vec, &dirs16, K0_SET[1], &lam20, &act_e8, 8);
        let ve20: Vec<f64> = z20e.iter().map(|v| v[0]).collect();
        let (m20e, cv20e) = mean_cv(&ve20);
        let z20z = scan_zym(&z3, &evz, &vecz, &dirs16, K0_SET[1], &lam20, &act_z, 8);
        let vz20: Vec<f64> = z20z.iter().map(|v| v[0]).collect();
        let (m20z, cv20z) = mean_cv(&vz20);
        let ve15: Vec<f64> = z_e8_55.iter().map(|v| v[2]).collect();
        let vz15: Vec<f64> = z_z3_55.iter().map(|v| v[2]).collect();
        let (_, cv15e) = mean_cv(&ve15);
        let (_, cv15z) = mean_cv(&vz15);
        println!("[off-origin] (a) origin, Lambda = 2.0, 16 dirs, k0 = 0.55:");
        println!("[off-origin]   E8: mean Z_YM = {:+.6e}, CV = {:.3e}%", m20e, cv20e);
        println!("[off-origin]   Z3: mean Z_YM = {:+.6e}, CV = {:.3e}%", m20z, cv20z);
        println!("[off-origin]   CV ratio Z3/E8 at Lambda = 2.0: {:.3e}", cv20z / cv20e.max(1e-300));
        println!("[off-origin]   for reference the main scan gives CV(E8) = {:.3e}% at Lambda = 1.5, ratio {:.3e}",
                 cv15e, cv15z / cv15e.max(1e-300));

        // (b) shifted window: breaks the global I_h centring on purpose
        let x0 = Vec3::new(0.37, 0.53, 0.29);
        let r_off = 3.0_f64;
        println!("[off-origin] (b) shifted window centre = ({:.2},{:.2},{:.2}), R_win = {:.2}; |x0| + R_win = {:.3} < R_int = {:.2}",
                 x0.x, x0.y, x0.z, r_off, x0.norm() + r_off, R_INT);
        let lam12 = [LAM_MAIN];
        let bg_off_e = window_background_win(&e8, &ev, &vec, &act_e8, &lam12, x0, r_off);
        let bg_off_z = window_background_win(&z3, &evz, &vecz, &act_z, &lam12, x0, r_off);
        let zoue = scan_zym_win(&e8, &ev, &vec, &dirs16, K0_SET[1], &lam12, &act_e8, 8, x0, r_off);
        let zouz = scan_zym_win(&z3, &evz, &vecz, &dirs16, K0_SET[1], &lam12, &act_z, 8, x0, r_off);
        let nb_e = n_b_win(&e8, K0_SET[1], x0, r_off);
        let nb_z = n_b_win(&z3, K0_SET[1], x0, r_off);
        let vals_e: Vec<f64> = zoue.iter().map(|v| v[0]).collect();
        let vals_z: Vec<f64> = zouz.iter().map(|v| v[0]).collect();
        let (me, cve) = mean_cv(&vals_e);
        let (mz, cvz) = mean_cv(&vals_z);
        let we = me - bg_off_e[0] / nb_e;
        let wz = mz - bg_off_z[0] / nb_z;
        println!("[off-origin]   E8: Z_YM_raw = {:+.6e}, window background = {:+.6e}, Z_YM_wave = {:+.6e}, CV = {:.3e}%",
                 me, bg_off_e[0] / nb_e, we, cve);
        println!("[off-origin]   Z3: Z_YM_raw = {:+.6e}, window background = {:+.6e}, Z_YM_wave = {:+.6e}, CV = {:.3e}%",
                 mz, bg_off_z[0] / nb_z, wz, cvz);
        println!("[off-origin]   Z3/E8 CV ratio = {:.3e}; wave amplitude ratio = {:.6}",
                 cvz / cve.max(1e-300), wz / we.max(1e-300));
    }

    println!("\n[stage 0a] pipeline complete, total {:.2}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Section 7: complex Hermitian eigendecomposition
//   Householder reduction to a complex tridiagonal, an exact diagonal phase
//   rotation to a real symmetric tridiagonal, then implicit QL (tqli) with
//   complex eigenvector accumulation.
// =============================================================================

/// Dense complex matrix product C = A B (all n x n, row major).
fn matmul_cpx(a: &[Cpx], b: &[Cpx], n: usize) -> Vec<Cpx> {
    let mut c = vec![Cpx::zero(); n * n];
    for i in 0..n {
        let ci = i * n;
        for k in 0..n {
            let aik = a[ci + k];
            if aik.re == 0.0 && aik.im == 0.0 { continue; }
            let bk = k * n;
            for j in 0..n {
                let bkj = b[bk + j];
                c[ci + j] = c[ci + j].add(aik.mul(bkj));
            }
        }
    }
    c
}

/// Frobenius norm of an n x n complex matrix.
fn frob(a: &[Cpx], n: usize) -> f64 {
    let mut s = 0.0_f64;
    for x in a.iter().take(n * n) { s += x.norm2(); }
    s.sqrt()
}

/// Full eigendecomposition of an n x n complex Hermitian matrix.
/// Returns (eigenvalues ascending, eigenvectors as columns in a row-major n x n matrix).
fn hermitian_eigen(a: &[Cpx], n: usize) -> (Vec<f64>, Vec<Cpx>) {
    assert!(n >= 2, "hermitian_eigen needs n >= 2");
    let mut m = a.to_vec();
    let mut q = vec![Cpx::zero(); n * n];
    for i in 0..n { q[i * n + i] = Cpx::new(1.0, 0.0); }

    // ---- Householder reduction to complex tridiagonal form ----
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

        // trailing block B <- H B H, with H = 1 - tau v v^dag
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
        // enforce exact Hermiticity of the trailing block against roundoff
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
        // transformed column and row
        m[(k + 1) * n + k] = alpha;
        m[k * n + (k + 1)] = alpha.conj();
        for i in 1..mlen {
            m[(k + 1 + i) * n + k] = Cpx::zero();
            m[k * n + (k + 1 + i)] = Cpx::zero();
        }
        // accumulate Q <- Q H
        for i in 0..n {
            let mut dot = Cpx::zero();
            for j in 0..mlen { dot = dot.add(q[i * n + k + 1 + j].mul(v[j])); }
            let dot_tau = dot.scale(tau);
            for j in 0..mlen {
                q[i * n + k + 1 + j] = q[i * n + k + 1 + j].sub(dot_tau.mul(v[j].conj()));
            }
        }
    }

    // ---- extract the real symmetric tridiagonal and the phase rotation ----
    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n]; // tqli convention: e[i] is the subdiagonal (i-1, i)
    let mut psi = vec![0.0_f64; n];
    for i in 0..n { d[i] = m[i * n + i].re; }
    for i in 0..(n - 1) {
        let ec = m[(i + 1) * n + i];
        e[i + 1] = ec.abs();
        psi[i + 1] = psi[i] - ec.im.atan2(ec.re);
    }

    // ---- implicit QL for the real tridiagonal, complex eigenvector accumulation ----
    let mut z = vec![Cpx::zero(); n * n];
    for i in 0..n { z[i * n + i] = Cpx::new(1.0, 0.0); }
    tqli(&mut d, &mut e, n, &mut z, n);

    // ---- undo the diagonal phase: column k of W' is scaled by exp(-i psi[k]) ----
    // z is stored COLUMN-major (z[col * n + row]).
    for j in 0..n {
        for k in 0..n {
            let x = z[j * n + k];
            let ph = -psi[k];
            let (cs, sn) = (ph.cos(), ph.sin());
            z[j * n + k] = Cpx::new(x.re * cs - x.im * sn, x.re * sn + x.im * cs);
        }
    }
    // V = Q W' with W' column-major: v[i][j] = sum_k q[i][k] * z[j][k]
    let mut v = vec![Cpx::zero(); n * n];
    for j in 0..n {
        let zc = &z[j * n..(j + 1) * n];
        for i in 0..n {
            let qr = &q[i * n..(i + 1) * n];
            let mut s = Cpx::zero();
            for k in 0..n {
                s = s.add(qr[k].mul(zc[k]));
            }
            v[i * n + j] = s;
        }
    }

    // ---- sort eigenvalues ascending and permute the columns ----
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

/// || H V - V diag(lam) ||_F / || H ||_F
fn eigen_residual(h: &[Cpx], vals: &[f64], vecs: &[Cpx], n: usize) -> f64 {
    let hv = matmul_cpx(h, vecs, n);
    let mut acc = vec![Cpx::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            acc[i * n + j] = hv[i * n + j].sub(vecs[i * n + j].scale(vals[j]));
        }
    }
    frob(&acc, n) / frob(h, n).max(1e-300)
}

/// || V^dag V - 1 ||_max
fn orthonormality_error(vecs: &[Cpx], n: usize) -> f64 {
    let mut maxerr = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let mut s = Cpx::zero();
            for k in 0..n { s = s.add(vecs[k * n + i].conj().mul(vecs[k * n + j])); }
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (s.re - target).abs().max(s.im.abs());
            if err > maxerr { maxerr = err; }
        }
    }
    maxerr
}

/// Analytic torus spectrum: 64 momenta, each giving +-E twice.
fn torus_analytic_spectrum(n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(4 * n * n * n);
    for mx in 0..n {
        for my in 0..n {
            for mz in 0..n {
                let k = [
                    2.0 * PI * mx as f64 / n as f64,
                    2.0 * PI * my as f64 / n as f64,
                    2.0 * PI * mz as f64 / n as f64,
                ];
                let mut mfac = m0v();
                let mut s2 = 0.0_f64;
                for j in 0..3 {
                    mfac += RW * (1.0 - k[j].cos());
                    s2 += k[j].sin().powi(2);
                }
                let ee = (mfac * mfac + s2).sqrt();
                out.push(ee);
                out.push(-ee);
                out.push(ee);
                out.push(-ee);
            }
        }
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out
}

// =============================================================================
// Section 8: exact Duhamel second variation of the spectral action
//   S(eps) = Tr F(H(eps)),  H(eps) = H_W[exp(i eps A)],
//   H_1 = i A (.) H_0,  H_2 = -A^2 (.) H_0,
//   S'' = sum_m F'(lam_m) <m|H_2|m> + sum_{m,n} g[lam_m,lam_n] |<m|H_1|n>|^2.
// =============================================================================

#[inline]
fn f_prime(x: f64, lam: f64) -> f64 {
    let inv = 1.0 / (lam * lam);
    (-2.0 * x * inv) * (-x * x * inv).exp()
}

/// Spectral function value F(lam) = exp(-lam^2/Lam^2).
#[inline]
fn f_val(x: f64, lam: f64) -> f64 {
    (-x * x / (lam * lam)).exp()
}

/// Physicists' Hermite polynomial H_k(u) for the even orders used here.
#[inline]
fn hermite_poly(k: usize, u: f64) -> f64 {
    match k {
        2 => 4.0 * u * u - 2.0,
        4 => (16.0 * u * u - 48.0) * u * u + 12.0,
        6 => ((64.0 * u * u - 480.0) * u * u + 720.0) * u * u - 120.0,
        _ => unreachable!("only even orders 2, 4, 6 are used"),
    }
}

/// d^k/dx^k exp(-x^2/Lam^2) = (-1)^k Lam^{-k} H_k(x/Lam) exp(-x^2/Lam^2).
#[inline]
fn f_deriv(k: usize, x: f64, lam: f64) -> f64 {
    let u = x / lam;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    sign * hermite_poly(k, u) / lam.powi(k as i32) * (-u * u).exp()
}

/// Divided difference g[a,b] = (F'(a) - F'(b)) / (a - b).
/// For |a - b| <= 1e-4 the 4th-order Taylor expansion around c = (a+b)/2 is used,
///   g = F''(c) + (h^2/6) F''''(c) + (h^4/120) F^(6)(c),  h = (a-b)/2,
/// which removes the cancellation of the direct quotient on near-degenerate pairs.
#[inline]
fn g_divided(a: f64, b: f64, lam: f64) -> f64 {
    let d = a - b;
    if d.abs() <= 1e-4 {
        let c = 0.5 * (a + b);
        let h2 = 0.25 * d * d;
        f_deriv(2, c, lam) + h2 / 6.0 * f_deriv(4, c, lam) + h2 * h2 / 120.0 * f_deriv(6, c, lam)
    } else {
        (f_prime(a, lam) - f_prime(b, lam)) / d
    }
}

/// Exact second Duhamel variation for a real 1-form A on the internal edges.
/// Returns (H_2 term, H_1 term, total).
fn duhamel_s2(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], field: &[f64], lam: f64) -> (f64, f64, f64) {
    let n = 4 * dec.pos.len();
    // Y = H_1 V, with H_1 = i A (.) H_0 on the off-diagonal blocks
    let mut y = vec![Cpx::zero(); n * n];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let a = field[eid];
        if a == 0.0 { continue; }
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        let blk = hopping_block(d3.scale(dec.star1[eid]), c, d);
        let ia = Cpx::new(0.0, a);
        let mia = Cpx::new(0.0, -a);
        for i in 0..4 {
            for j in 0..4 {
                let f = ia.mul(blk[i][j]);
                let fb = mia.mul(blk[j][i].conj());
                let row_u = (4 * u + i) * n;
                let row_v = (4 * v + i) * n;
                for m in 0..n {
                    y[row_u + m] = y[row_u + m].add(f.mul(evecs[(4 * v + j) * n + m]));
                    y[row_v + m] = y[row_v + m].add(fb.mul(evecs[(4 * u + j) * n + m]));
                }
            }
        }
    }
    // B = V^dag Y
    let mut b = vec![Cpx::zero(); n * n];
    for p in 0..n {
        let bp = p * n;
        for row in 0..n {
            let vc = evecs[row * n + p].conj();
            if vc.re == 0.0 && vc.im == 0.0 { continue; }
            let yr = row * n;
            for q in 0..n {
                b[bp + q] = b[bp + q].add(vc.mul(y[yr + q]));
            }
        }
    }
    // <m|H_2|m> = -sum_e A_e^2 <m|block_e|m>
    let mut d2 = vec![0.0_f64; n];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let a2 = field[eid] * field[eid];
        if a2 == 0.0 { continue; }
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        let blk = hopping_block(d3.scale(dec.star1[eid]), c, d);
        for m in 0..n {
            let mut s = Cpx::zero();
            for i in 0..4 {
                for j in 0..4 {
                    s = s.add(evecs[(4 * u + i) * n + m].conj().mul(blk[i][j]).mul(evecs[(4 * v + j) * n + m]));
                }
            }
            // the edge contributes through BOTH ordered blocks (u,v) and (v,u)
            d2[m] -= 2.0 * a2 * s.re;
        }
    }
    let mut t1 = 0.0_f64;
    let mut t2 = 0.0_f64;
    for m in 0..n {
        t1 += f_prime(evals[m], lam) * d2[m];
        let a = evals[m];
        let bm_row = m * n;
        for q in 0..n {
            let bmq = b[bm_row + q].norm2();
            if bmq == 0.0 { continue; }
            let bb = evals[q];
            t2 += g_divided(a, bb, lam) * bmq;
        }
    }
    (t1, t2, t1 + t2)
}

/// Pure-gauge 1-form A_uv = phi_u - phi_v (the gauge orbit of U = 1).
fn pure_gauge_field(dec: &DecComplex, seed0: u64) -> Vec<f64> {
    let mut seed = seed0;
    // generic pure-gauge field of unit amplitude: phi in [0, 1), |A_uv| = O(1)
    let phi: Vec<f64> = (0..dec.pos.len()).map(|_| 0.5 * (lcg_next(&mut seed) + 1.0)).collect();
    dec.edges.iter().map(|&(u, v)| phi[u] - phi[v]).collect()
}

/// Plane-wave background A_uv = W(r_mid) (eps_hat . dx) cos(k . x_mid).
fn plane_wave_field(dec: &DecComplex, eps_hat: Vec3, k: Vec3) -> Vec<f64> {
    let mut a = vec![0.0_f64; dec.edges.len()];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let r = xm.norm();
        if r >= R_WIN { continue; }
        let w = (PI * r / (2.0 * R_WIN)).cos().powi(2);
        let d = dec.pos[v].sub(dec.pos[u]);
        a[eid] = w * eps_hat.dot(d) * k.dot(xm).cos();
    }
    a
}

/// Tr F(H) for the dressed operator at coupling eps (finite-difference reference).
fn tr_f_dressed(dec: &DecComplex, field: &[f64], eps: f64, lam: f64) -> f64 {
    let n = 4 * dec.pos.len();
    let phases: Vec<f64> = field.iter().map(|a| eps * a).collect();
    let h = assemble_h(dec, Some(&phases));
    let (ev, _vec) = hermitian_eigen(&h, n);
    let mut s = 0.0_f64;
    for &x in &ev { s += f_val(x, lam); }
    s
}

// =============================================================================
// Section 9: packed (cos + i sin) Duhamel transform and active-row acceleration
//   A^(+) = A_cos + i A_sin,  H_1^(+) = i A^(+) (.) H_0,
//   S''_cos + S''_sin = sum_m F'(lam_m) <m|H_2^sum|m> + sum_{m,n} g |B^(+)_mn|^2
//   with H_2^sum = -(A_cos^2 + A_sin^2) (.) H_0 = -|A^(+)|^2 (.) H_0.
// =============================================================================

/// Y = H_1^(+) V for the packed complex 1-form A^(+) = a_cos + i a_sin.
fn apply_packed_h1(dec: &DecComplex, evecs: &[Cpx], a_cos: &[f64], a_sin: &[f64]) -> Vec<Cpx> {
    let n = 4 * dec.pos.len();
    let mut y = vec![Cpx::zero(); n * n];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let ac = a_cos[eid];
        let asn = a_sin[eid];
        if ac == 0.0 && asn == 0.0 { continue; }
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        let blk = hopping_block(d3.scale(dec.star1[eid]), c, d);
        // i A^(+) = -a_sin + i a_cos ; -i A^(+) = a_sin - i a_cos
        let iap = Cpx::new(-asn, ac);
        let miap = Cpx::new(asn, -ac);
        for i in 0..4 {
            for j in 0..4 {
                let f = iap.mul(blk[i][j]);
                let fb = miap.mul(blk[j][i].conj());
                let row_u = (4 * u + i) * n;
                let row_v = (4 * v + i) * n;
                for m in 0..n {
                    y[row_u + m] = y[row_u + m].add(f.mul(evecs[(4 * v + j) * n + m]));
                    y[row_v + m] = y[row_v + m].add(fb.mul(evecs[(4 * u + j) * n + m]));
                }
            }
        }
    }
    y
}

/// B^(+) = V_act^dag Y_act, with the rows restricted to the sites that touch a
/// non-zero field. Threaded over output rows; deterministic by construction.
/// Structure-of-arrays inner loop with four output rows per pass: branchless
/// real FMA only, so the compiler can vectorise it (the previous version had an
/// always-false branch in the innermost loop that blocked NEON vectorisation).
fn b_matrix_active(v: &[Cpx], y: &[Cpx], n: usize, act: &[usize], nthreads: usize) -> Vec<Cpx> {
    let nn = n * n;
    let mut vre = vec![0.0_f64; nn];
    let mut vim = vec![0.0_f64; nn];
    let mut yre = vec![0.0_f64; nn];
    let mut yim = vec![0.0_f64; nn];
    for i in 0..nn {
        vre[i] = v[i].re;
        vim[i] = v[i].im;
        yre[i] = y[i].re;
        yim[i] = y[i].im;
    }
    // hand the shared SoA buffers to the threads as shared references
    let (vre, vim, yre, yim) = (&vre, &vim, &yre, &yim);
    let mut bre = vec![0.0_f64; nn];
    let mut bim = vec![0.0_f64; nn];
    let chunk_rows = (n + nthreads - 1) / nthreads;
    let chunk = chunk_rows * n;
    std::thread::scope(|s| {
        let pairs: Vec<(&mut [f64], &mut [f64])> =
            bre.chunks_mut(chunk).zip(bim.chunks_mut(chunk)).collect();
        for (t, (brc, bic)) in pairs.into_iter().enumerate() {
            let p0 = t * chunk_rows;
            s.spawn(move || {
                let nrows = brc.len() / n;
                let mut lp = 0usize;
                while lp + 4 <= nrows {
                    let ob = lp * n;
                    for &row in act {
                        let yb = row * n;
                        let vb = yb + p0 + lp;
                        let v0r = vre[vb];
                        let v0i = -vim[vb];
                        let v1r = vre[vb + 1];
                        let v1i = -vim[vb + 1];
                        let v2r = vre[vb + 2];
                        let v2i = -vim[vb + 2];
                        let v3r = vre[vb + 3];
                        let v3i = -vim[vb + 3];
                        for q in 0..n {
                            let yr = yre[yb + q];
                            let yi = yim[yb + q];
                            let mut j = ob + q;
                            brc[j] += v0r * yr - v0i * yi;
                            bic[j] += v0r * yi + v0i * yr;
                            j += n;
                            brc[j] += v1r * yr - v1i * yi;
                            bic[j] += v1r * yi + v1i * yr;
                            j += n;
                            brc[j] += v2r * yr - v2i * yi;
                            bic[j] += v2r * yi + v2i * yr;
                            j += n;
                            brc[j] += v3r * yr - v3i * yi;
                            bic[j] += v3r * yi + v3i * yr;
                        }
                    }
                    lp += 4;
                }
                while lp < nrows {
                    let ob = lp * n;
                    for &row in act {
                        let yb = row * n;
                        let vb = yb + p0 + lp;
                        let vr = vre[vb];
                        let vi = -vim[vb];
                        for q in 0..n {
                            let yr = yre[yb + q];
                            let yi = yim[yb + q];
                            brc[ob + q] += vr * yr - vi * yi;
                            bic[ob + q] += vr * yi + vi * yr;
                        }
                    }
                    lp += 1;
                }
            });
        }
    });
    let mut b = vec![Cpx::zero(); nn];
    for i in 0..nn {
        b[i] = Cpx::new(bre[i], bim[i]);
    }
    b
}

/// Matrix rows (4 * site + spinor) touched by an edge whose midpoint lies inside
/// the field window. All other rows of Y = H_1 V are identically zero.
fn active_rows(dec: &DecComplex) -> Vec<usize> {
    let mut mark = vec![false; dec.pos.len()];
    for &(u, v) in dec.edges.iter() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        if xm.norm() < R_WIN {
            mark[u] = true;
            mark[v] = true;
        }
    }
    let mut out = Vec::new();
    for u in 0..dec.pos.len() {
        if mark[u] {
            for a in 0..4 { out.push(4 * u + a); }
        }
    }
    out
}

/// Packed Duhamel terms for every Lambda: returns (H_2 term, H_1 term, total) per Lambda.
/// d2 (the H_2 diagonal) is Lambda-independent and computed once; B^(+) is
/// computed once and contracted with the three divided-difference kernels.
fn packed_duhamel_terms(
    dec: &DecComplex,
    evals: &[f64],
    evecs: &[Cpx],
    a_cos: &[f64],
    a_sin: &[f64],
    lams: &[f64],
    act: &[usize],
    nthreads: usize,
) -> Vec<(f64, f64, f64)> {
    let n = 4 * dec.pos.len();
    // <m|H_2^sum|m> = -2 sum_e (a_cos^2 + a_sin^2) Re(v_m(u)^dag blk v_m(v))
    let mut d2 = vec![0.0_f64; n];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let a2 = a_cos[eid] * a_cos[eid] + a_sin[eid] * a_sin[eid];
        if a2 == 0.0 { continue; }
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * RW * dec.star1[eid] / sq;
        let blk = hopping_block(d3.scale(dec.star1[eid]), c, d);
        for m in 0..n {
            let mut s = Cpx::zero();
            for i in 0..4 {
                for j in 0..4 {
                    s = s.add(evecs[(4 * u + i) * n + m].conj().mul(blk[i][j]).mul(evecs[(4 * v + j) * n + m]));
                }
            }
            d2[m] -= 2.0 * a2 * s.re;
        }
    }
    let y = apply_packed_h1(dec, evecs, a_cos, a_sin);
    let b = b_matrix_active(evecs, &y, n, act, nthreads);
    let mut out = Vec::with_capacity(lams.len());
    for &lam in lams {
        let mut t1 = 0.0_f64;
        for m in 0..n { t1 += f_prime(evals[m], lam) * d2[m]; }
        let mut t2 = 0.0_f64;
        for m in 0..n {
            let a = evals[m];
            let bm = m * n;
            for q in 0..n {
                let bmq = b[bm + q].norm2();
                if bmq == 0.0 { continue; }
                let bb = evals[q];
                t2 += g_divided(a, bb, lam) * bmq;
            }
        }
        out.push((t1, t2, t1 + t2));
    }
    out
}

/// Deterministic transverse orthonormal basis of the plane perpendicular to khat.
fn transverse_basis(khat: Vec3) -> (Vec3, Vec3) {
    let refv = if khat.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let e1 = khat.cross(refv).unit();
    let e2 = khat.cross(e1).unit();
    (e1, e2)
}

/// Upper-hemisphere Fibonacci directions: z_i = (i + 1/2)/N in (0,1).
fn fibonacci_directions(n: usize) -> Vec<Vec3> {
    let ga = PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let z = (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let phi = ga * i as f64;
            Vec3::new(r * phi.cos(), r * phi.sin(), z)
        })
        .collect()
}

// =============================================================================
// Section 10: Z_YM direction scan
// =============================================================================

/// Window weight W(r) = cos^2(pi r / (2 rw)), zero beyond rw.
#[inline]
fn window_w(r: f64, rw: f64) -> f64 {
    if r >= rw { 0.0 } else { (PI * r / (2.0 * rw)).cos().powi(2) }
}

/// Z_YM(khat, k0) = S''_avg / N_B for every direction and every Lambda.
/// S''_avg = (1/2) sum_{a=1,2} (S''[eps_a, cos] + S''[eps_a, sin]) with the two
/// transverse polarisations eps_a, packed into a single complex transform each.
fn scan_zym_win(
    dec: &DecComplex,
    evals: &[f64],
    evecs: &[Cpx],
    dirs: &[Vec3],
    k0: f64,
    lams: &[f64],
    act: &[usize],
    nthreads: usize,
    wc: Vec3,
    wr: f64,
) -> Vec<Vec<f64>> {
    let mut nb = 0.0_f64;
    for u in 0..dec.pos.len() {
        let w = window_w(dec.pos[u].sub(wc).norm(), wr);
        nb += dec.vol[u] * w * w;
    }
    nb *= k0 * k0;
    let mut out = vec![vec![0.0_f64; lams.len()]; dirs.len()];
    for (di, &kh) in dirs.iter().enumerate() {
        let (e1, e2) = transverse_basis(kh);
        let kv = kh.scale(k0);
        let mut acc = vec![0.0_f64; lams.len()];
        for epsv in [e1, e2] {
            let mut ac = vec![0.0_f64; dec.edges.len()];
            let mut asn = vec![0.0_f64; dec.edges.len()];
            for (eid, &(u, v)) in dec.edges.iter().enumerate() {
                let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
                let w = window_w(xm.sub(wc).norm(), wr);
                if w == 0.0 { continue; }
                let d = dec.pos[v].sub(dec.pos[u]);
                let amp = w * epsv.dot(d);
                let ph = kv.dot(xm);
                ac[eid] = amp * ph.cos();
                asn[eid] = amp * ph.sin();
            }
            let terms = packed_duhamel_terms(dec, evals, evecs, &ac, &asn, lams, act, nthreads);
            for i in 0..lams.len() { acc[i] += terms[i].2; }
        }
        for i in 0..lams.len() { out[di][i] = 0.5 * acc[i] / nb; }
    }
    out
}

/// Canonical origin-centred window (radius R_WIN).
fn scan_zym(
    dec: &DecComplex,
    evals: &[f64],
    evecs: &[Cpx],
    dirs: &[Vec3],
    k0: f64,
    lams: &[f64],
    act: &[usize],
    nthreads: usize,
) -> Vec<Vec<f64>> {
    scan_zym_win(dec, evals, evecs, dirs, k0, lams, act, nthreads, Vec3::zero(), R_WIN)
}

// =============================================================================
// Section 11: statistics, real spherical harmonics (direct estimator + OLS),
//             and the 3D fermion area law
// =============================================================================

fn mean_cv(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, 100.0 * var.sqrt() / mean.abs().max(1e-300))
}

fn legendre(l: usize, x: f64) -> f64 {
    match l {
        2 => (3.0 * x * x - 1.0) / 2.0,
        4 => { let x2 = x * x; (35.0 * x2 * x2 - 30.0 * x2 + 3.0) / 8.0 }
        6 => { let x2 = x * x; let x4 = x2 * x2; (231.0 * x4 * x2 - 315.0 * x4 + 105.0 * x2 - 5.0) / 16.0 }
        _ => 1.0,
    }
}

/// Direct harmonic estimator: A_l = sqrt((2l+1)/N^2 sum_ij f_i f_j P_l(ki.kj)).
fn ylm_estimator(f: &[f64], dirs: &[Vec3]) -> [f64; 3] {
    let n = dirs.len();
    let mut s = [0.0_f64; 3];
    for i in 0..n {
        let di = dirs[i];
        let fi = f[i];
        let mut acc = [0.0_f64; 3];
        for j in 0..n {
            let x = di.dot(dirs[j]);
            let fj = f[j];
            acc[0] += fj * legendre(2, x);
            acc[1] += fj * legendre(4, x);
            acc[2] += fj * legendre(6, x);
        }
        s[0] += fi * acc[0];
        s[1] += fi * acc[1];
        s[2] += fi * acc[2];
    }
    let nn = (n * n) as f64;
    [(2.0, 0), (4.0, 1), (6.0, 2)].map(|(l, i)| {
        (((2.0 * l + 1.0) * s[i] / nn).max(0.0)).sqrt()
    })
}

/// Associated Legendre P_l^m(x), no Condon-Shortley phase.
fn assoc_legendre(l: usize, m: usize, x: f64) -> f64 {
    let s = (1.0 - x * x).max(0.0).sqrt();
    let mut pmm = 1.0;
    for i in 1..=m { pmm *= (2 * i - 1) as f64 * s; }
    if l == m { return pmm; }
    let mut pm1 = (2 * m + 1) as f64 * x * pmm;
    if l == m + 1 { return pm1; }
    let mut pl = 0.0;
    for ll in (m + 2)..=l {
        pl = ((2 * ll - 1) as f64 * x * pm1 - (ll + m - 1) as f64 * pmm) / (ll - m) as f64;
        pmm = pm1;
        pm1 = pl;
    }
    pl
}

/// Real spherical harmonics with even l = 0,2,4,6 (28 functions), unit L2 norm.
fn ylm_even_basis(k: Vec3, lmax: usize, out: &mut Vec<f64>) {
    out.clear();
    let ct = k.z.clamp(-1.0, 1.0);
    let phi = k.y.atan2(k.x);
    let ls: &[usize] = if lmax <= 4 { &[0, 2, 4] } else { &[0, 2, 4, 6] };
    for &l in ls {
        out.push(((2 * l + 1) as f64 / (4.0 * PI)).sqrt() * assoc_legendre(l, 0, ct));
        for m in 1..=l {
            let mut ratio = 1.0_f64;
            for i in (l - m + 1)..=(l + m) { ratio /= i as f64; }
            let norm = (2.0 * (2 * l + 1) as f64 / (4.0 * PI) * ratio).sqrt();
            let p = assoc_legendre(l, m, ct);
            out.push(norm * p * (m as f64 * phi).cos());
            out.push(norm * p * (m as f64 * phi).sin());
        }
    }
}

/// Solve M c = b (dense, partial pivoting). Returns the solution and the
/// smallest pivot ratio (a cheap conditioning indicator).
fn solve_dense(mut m: Vec<Vec<f64>>, mut b: Vec<f64>) -> (Vec<f64>, f64) {
    let n = b.len();
    let mut min_pivot = f64::INFINITY;
    let mut max_pivot = 0.0_f64;
    for col in 0..n {
        let mut piv = col;
        for r in col..n {
            if m[r][col].abs() > m[piv][col].abs() { piv = r; }
        }
        if piv != col {
            m.swap(col, piv);
            b.swap(col, piv);
        }
        let p = m[col][col];
        if p.abs() > max_pivot { max_pivot = p.abs(); }
        if p.abs() < min_pivot { min_pivot = p.abs(); }
        if p.abs() < 1e-300 { continue; }
        for r in (col + 1)..n {
            let f = m[r][col] / p;
            if f == 0.0 { continue; }
            for c in col..n { m[r][c] -= f * m[col][c]; }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for col in (0..n).rev() {
        let p = m[col][col];
        if p.abs() < 1e-300 { continue; }
        let mut acc = b[col];
        for c in (col + 1)..n { acc -= m[col][c] * x[c]; }
        x[col] = acc / p;
    }
    (x, min_pivot / max_pivot.max(1e-300))
}

/// Unbiased least-squares separation of the even harmonics l = 0,2,4,6.
/// Returns (A_2, A_4, A_6) and the conditioning indicator.
fn ylm_ols(f: &[f64], dirs: &[Vec3], lmax: usize) -> ([f64; 3], f64, f64, f64) {
    let nb = if lmax <= 4 { 15usize } else { 28 };
    let nd = dirs.len();
    let mut basis = Vec::with_capacity(nb);
    let mut a = vec![vec![0.0_f64; nb]; nd];
    for i in 0..nd {
        ylm_even_basis(dirs[i], lmax, &mut basis);
        for j in 0..nb { a[i][j] = basis[j]; }
    }
    let mut gram = vec![vec![0.0_f64; nb]; nb];
    let mut rhs = vec![0.0_f64; nb];
    for i in 0..nd {
        for p in 0..nb {
            rhs[p] += a[i][p] * f[i];
            for q in 0..nb { gram[p][q] += a[i][p] * a[i][q]; }
        }
    }
    let (c, cond) = solve_dense(gram, rhs);
    // A_l^2 = (1/4pi) sum_m c_lm^2 ; l index blocks: 0 -> [0,1), 2 -> [1,6), 4 -> [6,15), 6 -> [15,28)
    let blocks: [(usize, usize, usize); 3] = [(2, 1, 6), (4, 6, 15), (6, 15, nb)];
    let mut out = [0.0_f64; 3];
    for (i, &(l, s, e)) in blocks.iter().enumerate() {
        let _ = l;
        let mut ss = 0.0_f64;
        for j in s..e { ss += c[j] * c[j]; }
        out[i] = (ss / (4.0 * PI)).sqrt();
    }
    let mut resid = 0.0_f64;
    let mut norm = 0.0_f64;
    for i in 0..nd {
        let mut pred = 0.0_f64;
        for j in 0..nb { pred += a[i][j] * c[j]; }
        resid += (f[i] - pred) * (f[i] - pred);
        norm += f[i] * f[i];
    }
    let rel = (resid / norm.max(1e-300)).sqrt();
    (out, cond, rel, resid.max(0.0).sqrt())
}

/// Cancellation-free fermionic entropy from w = lambda (1 - lambda) in [0, 1/4].
fn binary_entropy_from_w(w: f64) -> f64 {
    if w <= 1e-30 { return 0.0; }
    let wc = w.min(0.25);
    let s = (1.0 - 4.0 * wc).max(0.0).sqrt();
    let lp = 0.5 * (1.0 + s);
    let lm = (2.0 * wc) / (1.0 + s);
    if lm <= 1e-300 { 0.0 } else { -(lp * (-lm).ln_1p() + lm * lm.ln()) }
}

/// Negative-energy sea projector C = sum_{lambda<0} |n><n| (dense n x n).
fn negative_sea_projector(evals: &[f64], evecs: &[Cpx], n: usize) -> Vec<Cpx> {
    let neg: Vec<usize> = (0..n).filter(|&m| evals[m] < 0.0).collect();
    let mut c = vec![Cpx::zero(); n * n];
    for &m in &neg {
        for i in 0..n {
            let vi = evecs[i * n + m];
            if vi.re == 0.0 && vi.im == 0.0 { continue; }
            let row = i * n;
            for j in 0..n {
                c[row + j] = c[row + j].add(vi.mul(evecs[j * n + m].conj()));
            }
        }
    }
    c
}

/// Entanglement entropy of the region S = {u : |x_u - c| < R} for the Dirac sea.
fn region_entropy(dec: &DecComplex, c_mat: &[Cpx], center: Vec3, radius: f64) -> Option<(f64, usize)> {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let sites: Vec<usize> = (0..nv).filter(|&u| dec.pos[u].sub(center).norm() < radius).collect();
    if sites.len() < 2 { return None; }
    let idx: Vec<usize> = sites.iter().flat_map(|&u| (0..4).map(move |a| 4 * u + a)).collect();
    let k = idx.len();
    let mut ca = vec![Cpx::zero(); k * k];
    for i in 0..k {
        for j in 0..k { ca[i * k + j] = c_mat[idx[i] * n + idx[j]]; }
    }
    // lambda -> w = lambda(1-lambda); sum the binary entropy over the spectrum of C_A
    let (lam, _vec) = hermitian_eigen(&ca, k);
    let mut s = 0.0_f64;
    for &x in &lam {
        let xc = x.clamp(0.0, 1.0);
        s += binary_entropy_from_w(xc * (1.0 - xc));
    }
    Some((s, sites.len()))
}

// =============================================================================
// Section 12: point-group orbit check, k0 = 0 window background, area-law units
// =============================================================================

/// Rodrigues rotation matrix about an arbitrary axis.
fn rodrigues(axis: Vec3, theta: f64) -> [[f64; 3]; 3] {
    let u = axis.unit();
    let c = theta.cos();
    let s = theta.sin();
    let t = 1.0 - c;
    [
        [c + u.x * u.x * t, u.x * u.y * t - u.z * s, u.x * u.z * t + u.y * s],
        [u.y * u.x * t + u.z * s, c + u.y * u.y * t, u.y * u.z * t - u.x * s],
        [u.z * u.x * t - u.y * s, u.z * u.y * t + u.x * s, c + u.z * u.z * t],
    ]
}

fn apply_rot(r: &[[f64; 3]; 3], v: Vec3) -> Vec3 {
    Vec3::new(
        r[0][0] * v.x + r[0][1] * v.y + r[0][2] * v.z,
        r[1][0] * v.x + r[1][1] * v.y + r[1][2] * v.z,
        r[2][0] * v.x + r[2][1] * v.y + r[2][2] * v.z,
    )
}

/// N_B(k0) = k0^2 sum_u V_u W(|x_u - wc|)^2.
fn n_b_win(dec: &DecComplex, k0: f64, wc: Vec3, wr: f64) -> f64 {
    let mut nb = 0.0_f64;
    for u in 0..dec.pos.len() {
        let w = window_w(dec.pos[u].sub(wc).norm(), wr);
        nb += dec.vol[u] * w * w;
    }
    nb * k0 * k0
}

fn n_b(dec: &DecComplex, k0: f64) -> f64 {
    n_b_win(dec, k0, Vec3::zero(), R_WIN)
}

/// Direction- and polarisation-averaged S'' at k0 = 0. The window envelope W(r)
/// itself carries a curl, B_win = grad W x eps, so this is a k0-independent
/// background that must be removed before dividing by k0^2.
fn window_background_win(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], act: &[usize], lams: &[f64], wc: Vec3, wr: f64) -> Vec<f64> {
    let axes = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let mut out = vec![0.0_f64; lams.len()];
    let mut cnt = 0.0_f64;
    for &ax in &axes {
        let (e1, e2) = transverse_basis(ax);
        for epsv in [e1, e2] {
            let mut ac = vec![0.0_f64; dec.edges.len()];
            let asn = vec![0.0_f64; dec.edges.len()];
            for (eid, &(u, v)) in dec.edges.iter().enumerate() {
                let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
                let w = window_w(xm.sub(wc).norm(), wr);
                if w == 0.0 { continue; }
                let d = dec.pos[v].sub(dec.pos[u]);
                ac[eid] = w * epsv.dot(d);
            }
            let terms = packed_duhamel_terms(dec, evals, evecs, &ac, &asn, lams, act, 8);
            for i in 0..lams.len() { out[i] += terms[i].2; }
            cnt += 1.0;
        }
    }
    for i in 0..lams.len() { out[i] /= cnt; }
    out
}

fn window_background(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], act: &[usize], lams: &[f64]) -> Vec<f64> {
    window_background_win(dec, evals, evecs, act, lams, Vec3::zero(), R_WIN)
}

fn print_k0_row(tag: &str, dec: &DecComplex, z: &[Vec<f64>], k0: f64, bg: f64, lam_idx: usize) {
    let vals: Vec<f64> = z.iter().map(|v| v[lam_idx]).collect();
    let (m, cv) = mean_cv(&vals);
    let nb = n_b(dec, k0);
    println!("[harm]   {} k0 = {:.2}: Z_YM_raw = {:+.6e}, CV = {:.3e}%, Z_YM_wave = {:+.6e}",
             tag, k0, m, cv, m - bg / nb);
}

// =============================================================================
// Wave 3 Part A (Exp 2B): discrete 4D time Wilson operator, c_EM^2 -> 1
// =============================================================================

fn e4_h0_omega(h0: &[Cpx], n: usize, nv: usize, wt: f64) -> Vec<Cpx> {
    let mut h = h0.to_vec();
    for u in 0..nv {
        for a in 0..4 {
            let i = (4 * u + a) * n + (4 * u + a);
            h[i] = h[i].add(Cpx::new(if a < 2 { wt } else { -wt }, 0.0));
        }
    }
    h
}

fn e4_omega_half(a: f64, lam: f64) -> Vec<(f64, f64)> {
    let w_max = (PI / a).min(6.5 * lam);
    let n_half = if a >= 0.40 { 8usize } else { 12usize };
    let dw = w_max / n_half as f64;
    (0..n_half).map(|j| ((j as f64 + 0.5) * dw, dw)).collect()
}

/// B = V_act^dag (O Phi_cpx V_act), op: 0 = I, 1 = Gamma_4, 2 = beta.
fn e4_transform_packed(dec: &DecComplex, evecs: &[Cpx], phi_re: &[f64], phi_im: &[f64], n: usize, op: u8) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let mut act_sites: Vec<usize> = Vec::with_capacity(nv);
    for u in 0..nv { if phi_re[u] != 0.0 || phi_im[u] != 0.0 { act_sites.push(u); } }
    let m_rows = 4 * act_sites.len();
    let mut vre = vec![0.0_f64; m_rows * n];
    let mut vim = vec![0.0_f64; m_rows * n];
    let mut yre = vec![0.0_f64; m_rows * n];
    let mut yim = vec![0.0_f64; m_rows * n];
    for (idx, &u) in act_sites.iter().enumerate() {
        let ph = Cpx::new(phi_re[u], phi_im[u]);
        for a in 0..4 {
            let src = (4 * u + a) * n;
            let dst = (4 * idx + a) * n;
            for q in 0..n { let v = evecs[src + q]; vre[dst + q] = v.re; vim[dst + q] = v.im; }
        }
        for q in 0..n {
            let pv = [
                ph.mul(evecs[(4 * u + 0) * n + q]),
                ph.mul(evecs[(4 * u + 1) * n + q]),
                ph.mul(evecs[(4 * u + 2) * n + q]),
                ph.mul(evecs[(4 * u + 3) * n + q]),
            ];
            let yv = match op {
                0 => pv,
                1 => [
                    Cpx::new(pv[2].im, -pv[2].re),
                    Cpx::new(pv[3].im, -pv[3].re),
                    Cpx::new(-pv[0].im, pv[0].re),
                    Cpx::new(-pv[1].im, pv[1].re),
                ],
                _ => [pv[0], pv[1], pv[2].scale(-1.0), pv[3].scale(-1.0)],
            };
            for a in 0..4 { let dst = (4 * idx + a) * n + q; yre[dst] = yv[a].re; yim[dst] = yv[a].im; }
        }
    }
    let mut bre = vec![0.0_f64; n * n];
    let mut bim = vec![0.0_f64; n * n];
    // L1-hot 4-column blocking (compare b_matrix_active): p outermost, row middle,
    // q innermost; the 4x n output block stays in L1.
    let mut lp = 0usize;
    while lp + 4 <= n {
        let ob = lp * n;
        for row in 0..m_rows {
            let rb = row * n;
            let v0r = vre[rb + lp]; let v0i = -vim[rb + lp];
            let v1r = vre[rb + lp + 1]; let v1i = -vim[rb + lp + 1];
            let v2r = vre[rb + lp + 2]; let v2i = -vim[rb + lp + 2];
            let v3r = vre[rb + lp + 3]; let v3i = -vim[rb + lp + 3];
            for q in 0..n {
                let yr = yre[rb + q]; let yi = yim[rb + q];
                let mut j = ob + q;
                bre[j] += v0r * yr - v0i * yi; bim[j] += v0r * yi + v0i * yr; j += n;
                bre[j] += v1r * yr - v1i * yi; bim[j] += v1r * yi + v1i * yr; j += n;
                bre[j] += v2r * yr - v2i * yi; bim[j] += v2r * yi + v2i * yr; j += n;
                bre[j] += v3r * yr - v3i * yi; bim[j] += v3r * yi + v3i * yr;
            }
        }
        lp += 4;
    }
    while lp < n {
        let ob = lp * n;
        for row in 0..m_rows {
            let rb = row * n;
            let vr = vre[rb + lp]; let vi = -vim[rb + lp];
            for q in 0..n {
                let yr = yre[rb + q]; let yi = yim[rb + q];
                bre[ob + q] += vr * yr - vi * yi;
                bim[ob + q] += vr * yi + vi * yr;
            }
        }
        lp += 1;
    }
    let mut out = vec![Cpx::zero(); n * n];
    for i in 0..(n * n) { out[i] = Cpx::new(bre[i], bim[i]); }
    out
}

fn e4_phi2_diag_packed(dec: &DecComplex, evecs: &[Cpx], phi_re: &[f64], phi_im: &[f64], n: usize, op: u8) -> Vec<f64> {
    let nv = dec.pos.len();
    let mut d = vec![0.0_f64; n];
    for u in 0..nv {
        let ph2 = phi_re[u] * phi_re[u] + phi_im[u] * phi_im[u];
        if ph2 == 0.0 { continue; }
        for m in 0..n {
            let v0 = evecs[(4 * u + 0) * n + m];
            let v1 = evecs[(4 * u + 1) * n + m];
            let v2 = evecs[(4 * u + 2) * n + m];
            let v3 = evecs[(4 * u + 3) * n + m];
            let s = match op {
                0 => v0.norm2() + v1.norm2() + v2.norm2() + v3.norm2(),
                1 => { let z = v0.conj().mul(v2).add(v1.conj().mul(v3)); 2.0 * z.im }
                _ => v0.norm2() + v1.norm2() - v2.norm2() - v3.norm2(),
            };
            d[m] += ph2 * s;
        }
    }
    d
}

fn e4_electric_packed(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], phi_re: &[f64], phi_im: &[f64], a: f64, w: f64, lam: f64) -> f64 {
    let n = 4 * dec.pos.len();
    let s = (w * a).sin() / a;
    let c = (w * a).cos();
    let wp = RW * (w * a).sin();
    let wpp = RW * a * c;
    let spp = -a * (w * a).sin();
    let inv2 = 1.0 / (lam * lam);
    let bp = e4_transform_packed(dec, evecs, phi_re, phi_im, n, 0);
    let bg = e4_transform_packed(dec, evecs, phi_re, phi_im, n, 1);
    let bb = e4_transform_packed(dec, evecs, phi_re, phi_im, n, 2);
    let d0 = e4_phi2_diag_packed(dec, evecs, phi_re, phi_im, n, 0);
    let dg = e4_phi2_diag_packed(dec, evecs, phi_re, phi_im, n, 1);
    let db = e4_phi2_diag_packed(dec, evecs, phi_re, phi_im, n, 2);
    let mut s2 = 0.0_f64;
    for m in 0..n {
        let half_m2 = (c * c + wp * wp + s * spp) * d0[m] + evals[m] * (spp * dg[m] + wpp * db[m]);
        s2 += -2.0 * inv2 * (-evals[m] * evals[m] * inv2).exp() * half_m2;
    }
    let mut s1 = 0.0_f64;
    for m in 0..n {
        let row = m * n;
        for q in 0..n {
            let x = bp[row + q].scale(2.0 * s * c).add(bb[row + q].scale((evals[m] + evals[q]) * wp));
            let y = bg[row + q].scale((evals[m] + evals[q]) * c);
            s1 += k_lambda(evals[m], evals[q], lam) * (x.norm2() + y.norm2());
        }
    }
    (-s * s * inv2).exp() * (s2 + s1 * inv2)
}

/// Magnetic cos+i sin edge fields.
fn e4_field_packed(dec: &DecComplex, eps: Vec3, k: Vec3, wr: f64) -> (Vec<f64>, Vec<f64>) {
    let mut ac = vec![0.0_f64; dec.edges.len()];
    let mut asn = vec![0.0_f64; dec.edges.len()];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let r = xm.norm();
        if r >= wr { continue; }
        let w = (PI * r / (2.0 * wr)).cos().powi(2);
        let d = dec.pos[v].sub(dec.pos[u]);
        let amp = w * eps.dot(d);
        let ph = k.dot(xm);
        ac[eid] = amp * ph.cos();
        asn[eid] = amp * ph.sin();
    }
    (ac, asn)
}

fn e4_field_bg(dec: &DecComplex, eps: Vec3, wr: f64) -> Vec<f64> {
    let mut ac = vec![0.0_f64; dec.edges.len()];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let r = xm.norm();
        if r >= wr { continue; }
        let w = (PI * r / (2.0 * wr)).cos().powi(2);
        let d = dec.pos[v].sub(dec.pos[u]);
        ac[eid] = w * eps.dot(d);
    }
    ac
}

fn exp2b() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 3 Part A (Exp 2B): discrete 4D time and c_EM^2 -> 1");
    println!("  R_box = {:.2}, R_int = {:.2}, R_win = {:.2}, m_0 = {:.2}, r_W = {:.2}, Lam = {:.2}",
             R_BOX, R_INT, R_WIN, M0, RW, LAM_MAIN);
    println!("=========================================================================\n");
    set_m0(0.05);
    let lam = LAM_MAIN;
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let k0 = 0.55_f64;
    let (e1, e2) = transverse_basis(dir);
    let k = dir.scale(k0);

    let dec_d = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let dec_z = build_dec_complex(generate_cubic_points(R_BOX), R_INT, "Z3");
    println!("[exp2b] D6: V = {}, E = {}; Z3: V = {}, E = {} (R_int = {:.2})",
             dec_d.pos.len(), dec_d.edges.len(), dec_z.pos.len(), dec_z.edges.len(), R_INT);

    // G3-1a constant potential zero mode
    {
        let n = 4 * dec_d.pos.len();
        let h0 = assemble_h(&dec_d, None);
        let ones = vec![1.0_f64; dec_d.pos.len()];
        let zeros = vec![0.0_f64; dec_d.pos.len()];
        let mut acc = 0.0_f64;
        for (w, dw) in e4_omega_half(1.0, lam) {
            let wt = RW * (1.0 - (w * 1.0).cos()) / 1.0;
            let hw = e4_h0_omega(&h0, n, dec_d.pos.len(), wt);
            let (evw, vecw) = hermitian_eigen(&hw, n);
            acc += 2.0 * dw * e4_electric_packed(&dec_d, &evw, &vecw, &ones, &zeros, 1.0, w, lam);
        }
        println!("[G3-1a] constant potential phi = 1, a_tau = 1.0: |integral S_E''| = {:.3e} (threshold < 1e-12) -> {}",
                 acc.abs(), if acc.abs() < 1e-12 { "PASS" } else { "CHECK" });
    }

    // G3-1b: finite-difference cross-check at V = 61, w = 0.73, a_tau = 1.0
    {
        let small = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), 2.5, "E8 small");
        let ns = 4 * small.pos.len();
        let h0s = assemble_h(&small, None);
        let ones = vec![1.0_f64; small.pos.len()];
        let zeros = vec![0.0_f64; small.pos.len()];
        let a = 1.0_f64;
        let w = 0.73_f64;
        let eps = 1e-3_f64;
        let s_at = |wv: f64| -> (f64, f64) {
            let st = (wv * a).sin() / a;
            let wt = RW * (1.0 - (wv * a).cos()) / a;
            (st, wt)
        };
        let mut fd_p = 0.0_f64;
        let mut fd_m = 0.0_f64;
        for &sgn in &[1.0_f64, -1.0] {
            let wv = sgn * w;
            let mut sv = [0.0_f64; 3];
            for (idx, &de) in [-eps, 0.0, eps].iter().enumerate() {
                let (st, wt) = s_at(wv + de);
                let mut d = h0s.clone();
                for u in 0..small.pos.len() {
                    for aa in 0..4 {
                        for bb in 0..4 {
                            let g = gamma4_entry(aa, bb);
                            let b = beta_entry(aa, bb);
                            if g.re != 0.0 || g.im != 0.0 || b.re != 0.0 {
                                let idx2 = (4 * u + aa) * ns + (4 * u + bb);
                                d[idx2] = d[idx2].add(g.scale(st)).add(b.scale(wt));
                            }
                        }
                    }
                }
                // S(eps) = Tr exp(-D^2/Lam^2)
                let mut d2 = vec![Cpx::zero(); ns * ns];
                for i in 0..ns {
                    for j in 0..ns {
                        let mut acc = Cpx::zero();
                        for l in 0..ns { acc = acc.add(d[i * ns + l].mul(d[l * ns + j])); }
                        d2[i * ns + j] = acc;
                    }
                }
                let (ev, _) = hermitian_eigen(&d2, ns);
                sv[idx] = ev.iter().map(|x| (-x / (lam * lam)).exp()).sum();
            }
            let fd = (sv[2] - 2.0 * sv[1] + sv[0]) / (eps * eps);
            if sgn > 0.0 { fd_p = fd; } else { fd_m = fd; }
        }
        let fd_avg = 0.5 * (fd_p + fd_m);
        let wt = RW * (1.0 - (w * a).cos()) / a;
        let hw = e4_h0_omega(&h0s, ns, small.pos.len(), wt);
        let (evw, vecw) = hermitian_eigen(&hw, ns);
        let ana = e4_electric_packed(&small, &evw, &vecw, &ones, &zeros, a, w, lam);
        let rel = (fd_avg - ana).abs() / ana.abs().max(1e-300);
        println!("[G3-1b] V = {}, w = 0.73, a_tau = 1.0: FD = {:+.8e}, analytic = {:+.8e}, rel = {:.3e} -> {}",
                 small.pos.len(), fd_avg, ana, rel, if rel < 1e-5 { "PASS" } else { "CHECK" });
    }

    // main scan
    let a_list = [0.01_f64, 0.50, 0.80, 1.00, 1.03];
    let norm = 1.0 / (PI.sqrt() * lam);
    for (tag, dec) in [("D6", &dec_d), ("Z3", &dec_z)] {
        let n = 4 * dec.pos.len();
        let nv = dec.pos.len();
        let h0 = assemble_h(dec, None);
        let act = active_rows(dec);
        let mut nb = 0.0_f64;
        for u in 0..nv { let w = window_w(dec.pos[u].norm(), R_WIN); nb += dec.vol[u] * w * w; }
        nb *= k0 * k0;
        let h0r = &h0;
        let actr = &act;
        println!("\n[Exp2B] {}: V = {}, nb = {:.6}", tag, nv, nb);
        println!("[Exp2B]   a_tau   Z_B(wave)        Z_E(wave)        c_EM^2 = Z_B/Z_E");
        for &a in &a_list {
            let grid = e4_omega_half(a, lam);
            let parts: Vec<(f64, f64)> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for (w, dw) in grid.iter().cloned() {
                    hs.push(sc.spawn(move || {
                        let st = (w * a).sin() / a;
                        let wt = RW * (1.0 - (w * a).cos()) / a;
                        let hw = e4_h0_omega(h0r, n, nv, wt);
                        let (evw, vecw) = hermitian_eigen(&hw, n);
                        let dec_arg = (-st * st / (lam * lam)).exp();
                        let (ac1, as1) = e4_field_packed(dec, e1, k, R_WIN);
                        let (ac2, as2) = e4_field_packed(dec, e2, k, R_WIN);
                        let t1 = packed_duhamel_terms(dec, &evw, &vecw, &ac1, &as1, &[lam], actr, 1)[0].2;
                        let t2 = packed_duhamel_terms(dec, &evw, &vecw, &ac2, &as2, &[lam], actr, 1)[0].2;
                        let b1 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e1, R_WIN), &vec![0.0; dec.edges.len()], &[lam], actr, 1)[0].2;
                        let b2 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e2, R_WIN), &vec![0.0; dec.edges.len()], &[lam], actr, 1)[0].2;
                        let zb_i = dec_arg * (0.5 * (t1 + t2) - 0.5 * (b1 + b2)) / nb;
                        let mut pr = vec![0.0_f64; nv];
                        let mut pi = vec![0.0_f64; nv];
                        let mut p0 = vec![0.0_f64; nv];
                        for u in 0..nv {
                            let r = dec.pos[u].norm();
                            if r >= R_WIN { continue; }
                            let wgt = (PI * r / (2.0 * R_WIN)).cos().powi(2);
                            p0[u] = wgt;
                            pr[u] = wgt * k.dot(dec.pos[u]).cos();
                            pi[u] = wgt * k.dot(dec.pos[u]).sin();
                        }
                        let sf = e4_electric_packed(dec, &evw, &vecw, &pr, &pi, a, w, lam);
                        let s0 = e4_electric_packed(dec, &evw, &vecw, &p0, &vec![0.0_f64; nv], a, w, lam);
                        let ze_i = (sf - s0) / nb;
                        (2.0 * dw * zb_i * norm, 2.0 * dw * ze_i * norm)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let zb: f64 = parts.iter().map(|p| p.0).sum();
            let ze: f64 = parts.iter().map(|p| p.1).sum();
            println!("[Exp2B] {:8.3}  {:+.8e}  {:+.8e}  {:8.5}", a, zb, ze, zb / ze.max(1e-300));
        }
    }
    println!("\n[exp2b] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Wave 3 Part A v2: exact 4^4 torus gate G3-1d + N16 zero mode + nonuniform FD
// =============================================================================

fn wave3_torus_shell(n_side: usize) -> DecComplex {
    let ns = n_side * n_side * n_side;
    DecComplex {
        name: "torus",
        pos: vec![Vec3::zero(); ns],
        vol: vec![1.0; ns],
        edges: Vec::new(),
        star1: Vec::new(),
        diag_sum: Vec::new(),
        div_err: 0.0,
        mean_coord: 0.0,
    }
}

/// Magnetic S'' on the periodic n^3 torus for A_y(x) = ay_site[u] on +y edges.
fn torus_y_duhamel_s2(n_side: usize, evals: &[f64], evecs: &[Cpx], ay_site: &[f64], lam: f64) -> f64 {
    let ns = n_side * n_side * n_side;
    let dim = 4 * ns;
    let blk = hopping_block(Vec3::new(0.0, 1.0, 0.0), 0.5, 0.5 * RW);
    let blk_b = hopping_block(Vec3::new(0.0, -1.0, 0.0), 0.5, 0.5 * RW);
    let mut h1 = vec![Cpx::zero(); dim * dim];
    let idx = |x: usize, y: usize, z: usize| (x * n_side + y) * n_side + z;
    for x in 0..n_side {
        for y in 0..n_side {
            for z in 0..n_side {
                let u = idx(x, y, z);
                let v = idx(x, (y + 1) % n_side, z);
                let a = ay_site[u];
                if a == 0.0 { continue; }
                let ia = Cpx::new(0.0, a);
                let mia = Cpx::new(0.0, -a);
                for i in 0..4 {
                    for j in 0..4 {
                        h1[(4 * u + i) * dim + (4 * v + j)] = h1[(4 * u + i) * dim + (4 * v + j)].add(blk[i][j].mul(ia));
                        h1[(4 * v + i) * dim + (4 * u + j)] = h1[(4 * v + i) * dim + (4 * u + j)].add(blk_b[i][j].mul(mia));
                    }
                }
            }
        }
    }
    // B = V^dag (H1 V)
    let y = matmul_cpx(&h1, evecs, dim);
    let mut b = vec![Cpx::zero(); dim * dim];
    for p in 0..dim {
        for row in 0..dim {
            let vc = evecs[row * dim + p].conj();
            if vc.re == 0.0 && vc.im == 0.0 { continue; }
            let hr = row * dim;
            let br = p * dim;
            for q in 0..dim {
                b[br + q] = b[br + q].add(vc.mul(y[hr + q]));
            }
        }
    }
    // H2: -2 a^2 <m|blk|m> per +y edge
    let mut d2 = vec![0.0_f64; dim];
    for x in 0..n_side {
        for y in 0..n_side {
            for z in 0..n_side {
                let u = idx(x, y, z);
                let v = idx(x, (y + 1) % n_side, z);
                let a2 = ay_site[u] * ay_site[u];
                if a2 == 0.0 { continue; }
                for m in 0..dim {
                    let mut s = Cpx::zero();
                    for i in 0..4 {
                        for j in 0..4 {
                            s = s.add(evecs[(4 * u + i) * dim + m].conj().mul(blk[i][j]).mul(evecs[(4 * v + j) * dim + m]));
                        }
                    }
                    d2[m] -= 2.0 * a2 * s.re;
                }
            }
        }
    }
    let mut t1 = 0.0_f64;
    let mut t2 = 0.0_f64;
    for m in 0..dim {
        t1 += f_prime(evals[m], lam) * d2[m];
        let br = m * dim;
        for q in 0..dim {
            let bmq = b[br + q].norm2();
            if bmq == 0.0 { continue; }
            t2 += g_divided(evals[m], evals[q], lam) * bmq;
        }
    }
    t1 + t2
}

fn exp2b_v2() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 3 Part A v2: exact 4^4 torus gate G3-1d");
    println!("=========================================================================\n");
    set_m0(0.05);
    let lam = LAM_MAIN;
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let n_side = 4usize;
    let ns = n_side * n_side * n_side;
    let dim = 4 * ns;
    let shell = wave3_torus_shell(n_side);
    let ay: Vec<f64> = (0..ns).map(|u| {
        let x = u / (n_side * n_side);
        (0.5 * PI * x as f64).cos()
    }).collect();
    let phi_t: Vec<f64> = ay.clone();
    let zeros = vec![0.0_f64; ns];

    // ---- G3-1d: exact 4^4 symmetry at a_tau = 1.0 (L_tau = 4) ----
    let h0t = torus_dense(n_side, None);
    let (ev0, vec0) = hermitian_eigen(&h0t, dim);
    let _ = (&ev0, &vec0);
    let mut sb = 0.0_f64;
    let mut se = 0.0_f64;
    for &(w, wt) in &[(0.0_f64, 1.0_f64), (0.5 * PI, 2.0), (PI, 1.0)] {
        let a = 1.0_f64;
        let wt_b = RW * (1.0 - (w * a).cos()) / a;
        let hw = e4_h0_omega(&h0t, dim, ns, wt_b);
        let (evw, vecw) = hermitian_eigen(&hw, dim);
        let st = (w * a).sin() / a;
        let s_b = (-st * st / (lam * lam)).exp() * torus_y_duhamel_s2(n_side, &evw, &vecw, &ay, lam);
        let s_e = e4_electric_packed(&shell, &evw, &vecw, &phi_t, &zeros, a, w, lam);
        sb += wt * s_b;
        se += wt * s_e;
    }
    let c44 = sb / se;
    println!("[G3-1d 4^4] a_tau = 1.0, L_tau = 4: S_B'' = {:+.8e}, S_E'' = {:+.8e}, c_EM^2 = {:.12} (|c-1| = {:.2e}) -> {}",
             sb, se, c44, (c44 - 1.0).abs(),
             if (c44 - 1.0).abs() < 1e-12 { "PASS" } else { "CHECK" });
    assert!((c44 - 1.0).abs() < 1e-12, "G3-1d 4^4 exact symmetry failed");

    // ---- G3-1d 4^3 x infinity (N_half = 16) at three a_tau ----
    for &a in &[0.01_f64, 1.00, 1.50] {
        let w_max = (PI / a).min(6.5 * lam);
        let nh = 16usize;
        let dw = w_max / nh as f64;
        let mut sb2 = 0.0_f64;
        let mut se2 = 0.0_f64;
        for j in 0..nh {
            let w = (j as f64 + 0.5) * dw;
            let wt_b = RW * (1.0 - (w * a).cos()) / a;
            let hw = e4_h0_omega(&h0t, dim, ns, wt_b);
            let (evw, vecw) = hermitian_eigen(&hw, dim);
            let st = (w * a).sin() / a;
            let s_b = (-st * st / (lam * lam)).exp() * torus_y_duhamel_s2(n_side, &evw, &vecw, &ay, lam);
            let s_e = e4_electric_packed(&shell, &evw, &vecw, &phi_t, &zeros, a, w, lam);
            sb2 += 2.0 * dw * s_b;
            se2 += 2.0 * dw * s_e;
        }
        println!("[G3-1d 4^3xinf] a_tau = {:.2}, N_half = 16: c_EM^2 = {:.6}", a, sb2 / se2);
    }

    // ---- G3-1a with N_half = 16 (8 cores) ----
    {
        let dec_d = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
        let n = 4 * dec_d.pos.len();
        let h0 = assemble_h(&dec_d, None);
        let ones = vec![1.0_f64; dec_d.pos.len()];
        let zeros2 = vec![0.0_f64; dec_d.pos.len()];
        let w_max = (PI / 1.0).min(6.5 * lam);
        let nh = 16usize;
        let dw = w_max / nh as f64;
        let h0r = &h0;
        let decr = &dec_d;
        let onesr = &ones;
        let zerosr = &zeros2;
        let parts: Vec<f64> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for j in 0..nh {
                let w = (j as f64 + 0.5) * dw;
                hs.push(sc.spawn(move || {
                    let wt_b = RW * (1.0 - w.cos()) / 1.0;
                    let hw = e4_h0_omega(h0r, n, decr.pos.len(), wt_b);
                    let (evw, vecw) = hermitian_eigen(&hw, n);
                    let s = e4_electric_packed(decr, &evw, &vecw, onesr, zerosr, 1.0, w, lam);
                    2.0 * dw * s
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let acc: f64 = parts.iter().sum();
        println!("[G3-1a N16] D6 constant potential: |integral S_E''| = {:.3e} (threshold < 1e-12) -> {}",
                 acc.abs(), if acc.abs() < 1e-12 { "PASS" } else { "CHECK" });
    }

    // ---- G3-1b non-constant potential (V = 61) ----
    {
        let small = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), 2.5, "E8 small");
        let ns2 = 4 * small.pos.len();
        let h0s = assemble_h(&small, None);
        let a = 1.0_f64;
        let w = 0.73_f64;
        let eps = 1e-3_f64;
        let mut phi = vec![0.0_f64; small.pos.len()];
        for u in 0..small.pos.len() {
            let r = small.pos[u].norm();
            let wgt = (PI * r / (2.0 * R_WIN)).cos().powi(2);
            phi[u] = wgt * dir.scale(w).dot(small.pos[u]).cos();
        }
        let mut fd_p = 0.0_f64;
        let mut fd_m = 0.0_f64;
        for &sgn in &[1.0_f64, -1.0] {
            let wv = sgn * w;
            let mut sv = [0.0_f64; 3];
            for (idx, &de) in [-eps, 0.0, eps].iter().enumerate() {
                let mut d = h0s.clone();
                for u in 0..small.pos.len() {
                    let st = ((wv + de * phi[u]) * a).sin() / a;
                    let wt = RW * (1.0 - ((wv + de * phi[u]) * a).cos()) / a;
                    for aa in 0..4 {
                        for bb in 0..4 {
                            let g = gamma4_entry(aa, bb);
                            let b = beta_entry(aa, bb);
                            if g.re != 0.0 || g.im != 0.0 || b.re != 0.0 {
                                let i2 = (4 * u + aa) * ns2 + (4 * u + bb);
                                d[i2] = d[i2].add(g.scale(st)).add(b.scale(wt));
                            }
                        }
                    }
                }
                let mut d2 = vec![Cpx::zero(); ns2 * ns2];
                for i in 0..ns2 {
                    for j in 0..ns2 {
                        let mut acc = Cpx::zero();
                        for l in 0..ns2 { acc = acc.add(d[i * ns2 + l].mul(d[l * ns2 + j])); }
                        d2[i * ns2 + j] = acc;
                    }
                }
                let (ev, _) = hermitian_eigen(&d2, ns2);
                sv[idx] = ev.iter().map(|x| (-x / (lam * lam)).exp()).sum();
            }
            let fd = (sv[2] - 2.0 * sv[1] + sv[0]) / (eps * eps);
            if sgn > 0.0 { fd_p = fd; } else { fd_m = fd; }
        }
        let fd_avg = 0.5 * (fd_p + fd_m);
        let wt = RW * (1.0 - w.cos()) / a;
        let hw = e4_h0_omega(&h0s, ns2, small.pos.len(), wt);
        let (evw, vecw) = hermitian_eigen(&hw, ns2);
        let ana = e4_electric_packed(&small, &evw, &vecw, &phi, &vec![0.0; small.pos.len()], a, w, lam);
        let rel = (fd_avg - ana).abs() / ana.abs().max(1e-300);
        println!("[G3-1b-nonconst] V = {}, phi = W2 cos(k.x), w = 0.73: FD = {:+.8e}, analytic = {:+.8e}, rel = {:.3e} -> {}",
                 small.pos.len(), fd_avg, ana, rel, if rel < 1e-5 { "PASS" } else { "CHECK" });
    }
    exp2b_scan();
    println!("\n[exp2b-v2] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

fn exp2b_scan() {
    let lam = LAM_MAIN;
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let k0 = 0.55_f64;
    let k = dir.scale(k0);
    let (e1, e2) = transverse_basis(dir);
    println!("\n[Step4] Paper 5 cavity scan (R_box = 7.5, R_int = 4.5, R_win = 3.8), k0 = 0.55");
    let wr = 3.80_f64;
    let dec_d5 = build_dec_complex(generate_e8_h3_points(7.5, W_PERP), 4.50, "E8/H3");
    let dec_z5 = build_dec_complex(generate_cubic_points(7.5), 4.50, "Z3");
    for (tag, dec) in [("D6", &dec_d5), ("Z3", &dec_z5)] {
        let n = 4 * dec.pos.len();
        let nv = dec.pos.len();
        let h0 = assemble_h(dec, None);
        let act = active_rows(dec);
        let mut nb = 0.0_f64;
        for u in 0..nv { let w = window_w(dec.pos[u].norm(), wr); nb += dec.vol[u] * w * w; }
        nb *= k0 * k0;
        let h0r = &h0;
        let actr = &act;
        println!("[Step4] {}: V = {}, E = {}, nb = {:.6}", tag, nv, dec.edges.len(), nb);
        let mut cvals: Vec<(f64, f64)> = Vec::new();
        for &a in &[0.01_f64, 0.80, 1.00, 1.15, 1.30, 1.50] {
            let grid = e4_omega_half(a, lam);
            let parts: Vec<(f64, f64)> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for (w, dw) in grid.iter().cloned() {
                    hs.push(sc.spawn(move || {
                        let st = (w * a).sin() / a;
                        let wt = RW * (1.0 - (w * a).cos()) / a;
                        let hw = e4_h0_omega(h0r, n, nv, wt);
                        let (evw, vecw) = hermitian_eigen(&hw, n);
                        let darg = (-st * st / (lam * lam)).exp();
                        let (ac1, as1) = e4_field_packed(dec, e1, k, wr);
                        let (ac2, as2) = e4_field_packed(dec, e2, k, wr);
                        let t1 = packed_duhamel_terms(dec, &evw, &vecw, &ac1, &as1, &[lam], actr, 1)[0].2;
                        let t2 = packed_duhamel_terms(dec, &evw, &vecw, &ac2, &as2, &[lam], actr, 1)[0].2;
                        let z = vec![0.0_f64; dec.edges.len()];
                        let b1 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e1, wr), &z, &[lam], actr, 1)[0].2;
                        let b2 = packed_duhamel_terms(dec, &evw, &vecw, &e4_field_bg(dec, e2, wr), &z, &[lam], actr, 1)[0].2;
                        let zb_i = darg * (0.5 * (t1 + t2) - 0.5 * (b1 + b2)) / nb;
                        let mut pr = vec![0.0_f64; nv];
                        let mut pi = vec![0.0_f64; nv];
                        let mut p0 = vec![0.0_f64; nv];
                        for u in 0..nv {
                            let r = dec.pos[u].norm();
                            if r >= wr { continue; }
                            let wgt = (PI * r / (2.0 * wr)).cos().powi(2);
                            p0[u] = wgt;
                            pr[u] = wgt * k.dot(dec.pos[u]).cos();
                            pi[u] = wgt * k.dot(dec.pos[u]).sin();
                        }
                        let sf = e4_electric_packed(dec, &evw, &vecw, &pr, &pi, a, w, lam);
                        let s0 = e4_electric_packed(dec, &evw, &vecw, &p0, &vec![0.0_f64; nv], a, w, lam);
                        let ze_i = (sf - s0) / nb;
                        (2.0 * dw * zb_i, 2.0 * dw * ze_i)
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let zb: f64 = parts.iter().map(|p| p.0).sum();
            let ze: f64 = parts.iter().map(|p| p.1).sum();
            let c = zb / ze.max(1e-300);
            cvals.push((a, c));
            println!("[Step4] {} a_tau = {:5.2}: Z_B = {:+.6e}, Z_E = {:+.6e}, c_EM^2 = {:.6}", tag, a, zb, ze, c);
        }
        let (a0, c0) = cvals[0];
        let refv = if tag == "D6" { 1.7399 } else { 1.7390 };
        println!("[G3-1c] {}: a_tau = {:.2} c_EM^2 = {:.6} vs Paper 5 ref {:.4} (rel {:.2e})",
                 tag, a0, c0, refv, (c0 - refv).abs() / refv);
        for w2 in cvals.windows(2) {
            if (w2[0].1 - 1.0) * (w2[1].1 - 1.0) < 0.0 {
                let t = (1.0 - w2[0].1) / (w2[1].1 - w2[0].1);
                println!("[Step4] {} c_EM^2 = 1.000 crossing at a_tau ~ {:.4}", tag, w2[0].0 + t * (w2[1].0 - w2[0].0));
            }
        }
    }

    // ---- Step 5: 16-direction I_h CV at R = 4.0, R_win = 3.3, a_tau = 1.0 ----
    println!("\n[Step5] 16-direction I_h CV at R_int = 4.0, R_win = 3.3, a_tau = 1.0, k0 = 0.55");
    let wr5 = 3.30_f64;
    let dec_d4 = build_dec_complex(generate_e8_h3_points(7.0, W_PERP), 4.0, "E8/H3");
    let dec_z4 = build_dec_complex(generate_cubic_points(7.0), 4.0, "Z3");
    let dirs = fibonacci_directions(16);
    let a = 1.0_f64;
    let mut cv_store: Vec<(String, f64, f64)> = Vec::new();
    for (tag, dec) in [("D6", &dec_d4), ("Z3", &dec_z4)] {
        let n = 4 * dec.pos.len();
        let nv = dec.pos.len();
        let h0 = assemble_h(dec, None);
        let act = active_rows(dec);
        let mut nb = 0.0_f64;
        for u in 0..nv { let w = window_w(dec.pos[u].norm(), wr5); nb += dec.vol[u] * w * w; }
        nb *= k0 * k0;
        let w_max = (PI / a).min(6.5 * lam);
        let nh = 8usize;
        let dw = w_max / nh as f64;
        let mut cache: Vec<(f64, Vec<f64>, Vec<Cpx>)> = Vec::new();
        for j in 0..nh {
            let w = (j as f64 + 0.5) * dw;
            let wt = RW * (1.0 - (w * a).cos()) / a;
            let hw = e4_h0_omega(&h0, n, nv, wt);
            let (ev, vc) = hermitian_eigen(&hw, n);
            cache.push((w, ev, vc));
        }
        let cache_r = &cache;
        let actr = &act;
        let res: Vec<(f64, f64)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for &d in &dirs {
                hs.push(sc.spawn(move || {
                    let (ee1, ee2) = transverse_basis(d);
                    let kk = d.scale(k0);
                    let mut zb = 0.0_f64;
                    let mut ze = 0.0_f64;
                    for (w, ev, vc) in cache_r.iter() {
                        let st = (w * a).sin() / a;
                        let darg = (-st * st / (lam * lam)).exp();
                        let (ac1, as1) = e4_field_packed(dec, ee1, kk, wr5);
                        let (ac2, as2) = e4_field_packed(dec, ee2, kk, wr5);
                        let t1 = packed_duhamel_terms(dec, ev, vc, &ac1, &as1, &[lam], actr, 1)[0].2;
                        let t2 = packed_duhamel_terms(dec, ev, vc, &ac2, &as2, &[lam], actr, 1)[0].2;
                        let z = vec![0.0_f64; dec.edges.len()];
                        let b1 = packed_duhamel_terms(dec, ev, vc, &e4_field_bg(dec, ee1, wr5), &z, &[lam], actr, 1)[0].2;
                        let b2 = packed_duhamel_terms(dec, ev, vc, &e4_field_bg(dec, ee2, wr5), &z, &[lam], actr, 1)[0].2;
                        zb += 2.0 * dw * darg * (0.5 * (t1 + t2) - 0.5 * (b1 + b2)) / nb;
                        let mut pr = vec![0.0_f64; nv];
                        let mut pi = vec![0.0_f64; nv];
                        let mut p0 = vec![0.0_f64; nv];
                        for u in 0..nv {
                            let r = dec.pos[u].norm();
                            if r >= wr5 { continue; }
                            let wgt = (PI * r / (2.0 * wr5)).cos().powi(2);
                            p0[u] = wgt;
                            pr[u] = wgt * kk.dot(dec.pos[u]).cos();
                            pi[u] = wgt * kk.dot(dec.pos[u]).sin();
                        }
                        let sf = e4_electric_packed(dec, ev, vc, &pr, &pi, a, *w, lam);
                        let s0 = e4_electric_packed(dec, ev, vc, &p0, &vec![0.0_f64; nv], a, *w, lam);
                        ze += 2.0 * dw * (sf - s0) / nb;
                    }
                    (zb, ze)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let zbs: Vec<f64> = res.iter().map(|p| p.0).collect();
        let zes: Vec<f64> = res.iter().map(|p| p.1).collect();
        let cv = |v: &[f64]| -> f64 {
            let m = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / v.len() as f64;
            100.0 * var.sqrt() / m.abs()
        };
        let cvb = cv(&zbs);
        let cve = cv(&zes);
        println!("[Step5] {}: Z_B CV = {:.4}%, Z_E CV = {:.4}% (16 directions)", tag, cvb, cve);
        cv_store.push((tag.to_string(), cvb, cve));
    }
    if cv_store.len() == 2 {
        let (_, db, de) = &cv_store[0];
        let (_, zb, ze) = &cv_store[1];
        println!("[Step5] suppression ratio CV(Z3)/CV(D6): Z_B = {:.2}x, Z_E = {:.2}x", zb / db, ze / de);
    }
}
