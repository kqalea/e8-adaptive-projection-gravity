// =============================================================================
// E8 Planck lattice: Paper 5 Stage 0b -- induced gravity smoke test
//   Metric deformation of the same outcenter-DEC Wilson-Dirac operator:
//     H_W[g] = H_kin[g] + H_wil[g],
//   with the covariant 1-hop kinetic block (dreibein + spin connection),
//   the DEC Wilson block and the 2-hop metric correction
//   0.5 r_W sum_u V_u D_i^dag Delta^{ij}_u D_j.
// -----------------------------------------------------------------------------
// Single-file Rust engine with zero external dependencies.
//   rustc -O e8_stage0b_induced_gravity_smoke.rs -o e8_stage0b && ./e8_stage0b
//
// Conventions (locked by the Stage 0b work order, Q1-Q5 answers):
//   * flat DEC data (star1, edge vectors, V_u) are exactly the Stage 0a ones;
//     the metric enters only through sqrt(g), the dreibein and Vtilde = sqrt(g) V.
//   * H_kin uses the INVERSE dreibein e_a{}^i = (g^{-1/2})_{ai};
//     the Levi-Civita connection uses the lower dreibein e_{ai} = (g^{+1/2})_{ai}.
//   * H_wil = Vtilde^{-1/2} [ K_flat + 0.5 r_W sum_u V_u D_i^dag Delta^{ij}_u D_j ] beta Vtilde^{-1/2} + m_0 beta,
//     with K_flat the flat DEC Wilson block (diagonal r_W/2 diag_sum, off-diagonal -0.5 r_W star1 U_spin),
//     Delta^{ij}_u = sqrt(g_u) g^{ij}(x_u) - delta^{ij}, and D_i the site-space covariant derivative
//     (D_i psi)_u = (1/(2 V_u)) sum_{v~u} star1(uv) (x_v - x_u)^i U_spin(u,v) psi_v.
//   * S'' uses the exact Duhamel spectral second variation with the free eigenbasis.
// =============================================================================

use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const SQRT5: f64 = 2.2360679774997896964;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948482;

const R_BOX: f64 = 7.5;
const W_PERP: f64 = 0.80;
const R_INT: f64 = 4.50;
const M0: f64 = 0.05;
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
const RW: f64 = 1.0;
static RWR_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn rwl() -> f64 {
    let b = RWR_BITS.load(std::sync::atomic::Ordering::Relaxed);
    if b == 0 { RW } else { f64::from_bits(b) }
}

#[inline]
fn set_rwl(x: f64) { RWR_BITS.store(x.to_bits(), std::sync::atomic::Ordering::Relaxed); }

static WCX_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WCY_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WCZ_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Window centre (defaults to the origin).
#[inline]
fn wc() -> Vec3 {
    Vec3::new(
        f64::from_bits(WCX_BITS.load(std::sync::atomic::Ordering::Relaxed)),
        f64::from_bits(WCY_BITS.load(std::sync::atomic::Ordering::Relaxed)),
        f64::from_bits(WCZ_BITS.load(std::sync::atomic::Ordering::Relaxed)),
    )
}

#[inline]
fn set_wc(v: Vec3) {
    WCX_BITS.store(v.x.to_bits(), std::sync::atomic::Ordering::Relaxed);
    WCY_BITS.store(v.y.to_bits(), std::sync::atomic::Ordering::Relaxed);
    WCZ_BITS.store(v.z.to_bits(), std::sync::atomic::Ordering::Relaxed);
}
const R_WIN: f64 = 3.80;
static RWIN_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn rw() -> f64 {
    let b = RWIN_BITS.load(std::sync::atomic::Ordering::Relaxed);
    if b == 0 { R_WIN } else { f64::from_bits(b) }
}

#[inline]
fn set_rw(x: f64) { RWIN_BITS.store(x.to_bits(), std::sync::atomic::Ordering::Relaxed); }
const LAM_MAIN: f64 = 1.20;
const K0_SET: [f64; 3] = [0.35, 0.55, 0.75];
const ETA: f64 = 1e-3;
const H_FD: f64 = 1e-5;
const CORE_R: f64 = 3.0;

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
                if (perp.norm2() < 0.25 && par.norm2() < 12.0)
                    || (par.norm2() < 0.30 && perp.norm2() < 12.0) {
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
        let diag = m0v() + 0.5 * rwl() * dec.diag_sum[u] / dec.vol[u];
        for i in 0..4 {
            h[(4 * u + i) * n + (4 * u + i)] = Cpx::new(if i < 2 { diag } else { -diag }, 0.0);
        }
    }
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let d3 = dec.pos[v].sub(dec.pos[u]);
        let sq = (dec.vol[u] * dec.vol[v]).sqrt();
        let c = 0.5 / sq;
        let d = 0.5 * rwl() * dec.star1[eid] / sq;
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
/// Deterministic uniform pseudo-random value in [-1, 1).
fn lcg_next(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}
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

#[inline]
fn hermite_poly(k: usize, u: f64) -> f64 {
    match k {
        2 => 4.0 * u * u - 2.0,
        4 => (16.0 * u * u - 48.0) * u * u + 12.0,
        6 => ((64.0 * u * u - 480.0) * u * u + 720.0) * u * u - 120.0,
        _ => unreachable!("only even orders 2, 4, 6 are used"),
    }
}

#[inline]
fn f_deriv(k: usize, x: f64, lam: f64) -> f64 {
    let u = x / lam;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    sign * hermite_poly(k, u) / lam.powi(k as i32) * (-u * u).exp()
}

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

// =============================================================================
// Section 13: 3D metric, dreibein, Levi-Civita spin connection, covariant H_W
// =============================================================================

/// Cyclic Jacobi eigendecomposition of a real symmetric 3x3 matrix.
fn sym3_eigen(a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut m = a;
    let mut v = [[0.0_f64; 3]; 3];
    for i in 0..3 { v[i][i] = 1.0; }
    for _sweep in 0..64 {
        let mut off = 0.0_f64;
        for p in 0..3 { for q in (p + 1)..3 { off += m[p][q] * m[p][q]; } }
        if off < 1e-32 { break; }
        for p in 0..3 {
            for q in (p + 1)..3 {
                if m[p][q].abs() < 1e-300 { continue; }
                let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let (mpp, mqq, mpq) = (m[p][p], m[q][q], m[p][q]);
                m[p][p] = c * c * mpp - 2.0 * s * c * mpq + s * s * mqq;
                m[q][q] = s * s * mpp + 2.0 * s * c * mpq + c * c * mqq;
                m[p][q] = 0.0;
                m[q][p] = 0.0;
                for r in 0..3 {
                    if r != p && r != q {
                        let (mrp, mrq) = (m[r][p], m[r][q]);
                        m[r][p] = c * mrp - s * mrq;
                        m[p][r] = m[r][p];
                        m[r][q] = s * mrp + c * mrq;
                        m[q][r] = m[r][q];
                    }
                    let (vrp, vrq) = (v[r][p], v[r][q]);
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    ([m[0][0], m[1][1], m[2][2]], v)
}

fn sym3_exp(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let (lam, q) = sym3_eigen(a);
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0_f64;
            for c in 0..3 { s += q[i][c] * lam[c].exp() * q[j][c]; }
            out[i][j] = s;
        }
    }
    out
}

/// Window W(r) and its first two radial derivatives (zero beyond rw).
#[inline]
fn w_derivs(r: f64, rw: f64) -> (f64, f64, f64) {
    if r >= rw { return (0.0, 0.0, 0.0); }
    let a = PI / (2.0 * rw);
    let w = (a * r).cos().powi(2);
    let wp = -a * (2.0 * a * r).sin();
    let wpp = -2.0 * a * a * (2.0 * a * r).cos();
    (w, wp, wpp)
}

#[derive(Clone, Copy)]
struct FrameAt {
    e_low: [[f64; 3]; 3],    // e_{ai} = (g^{+1/2})_{ai}
    e_inv: [[f64; 3]; 3],    // e_a{}^i = (g^{-1/2})_{ai}
    sqrt_g: f64,
    delta_ij: [[f64; 3]; 3], // sqrt(g) g^{ij} - delta^{ij}
    delta_e_inv: [[f64; 3]; 3], // e^{-1} - I, from mu without cancellation
    delta_g: [[f64; 3]; 3],     // g - I
}

fn frame_from_delta_g(dg: [[f64; 3]; 3]) -> FrameAt {
    let (mu, q) = sym3_eigen(dg);
    let mut e_low = [[0.0_f64; 3]; 3];
    let mut e_inv = [[0.0_f64; 3]; 3];
    let mut g_inv = [[0.0_f64; 3]; 3];
    let mut det = 1.0_f64;
    for c in 0..3 { det *= 1.0 + mu[c]; }
    let sqrt_g = det.max(0.0).sqrt();
    for i in 0..3 {
        for j in 0..3 {
            let mut a = 0.0;
            let mut b = 0.0;
            let mut g = 0.0;
            for c in 0..3 {
                let ev = (1.0 + mu[c]).max(1e-30);
                a += q[i][c] * ev.sqrt() * q[j][c];
                b += q[i][c] / ev.sqrt() * q[j][c];
                g += q[i][c] / ev * q[j][c];
            }
            e_low[i][j] = a;
            e_inv[i][j] = b;
            g_inv[i][j] = g;
        }
    }
    let mut dij = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            dij[i][j] = sqrt_g * g_inv[i][j] - if i == j { 1.0 } else { 0.0 };
        }
    }
    // delta_e_inv = Q diag(1/sqrt(1+mu) - 1) Q^T, with
    //   1/sqrt(1+mu) - 1 = -mu / (sqrt(1+mu) (1 + sqrt(1+mu)))
    let mut delta_e_inv = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0_f64;
            for c in 0..3 {
                let ev = (1.0 + mu[c]).max(1e-30);
                let f = -mu[c] / (ev.sqrt() * (1.0 + ev.sqrt()));
                s += q[i][c] * f * q[j][c];
            }
            delta_e_inv[i][j] = s;
        }
    }
    FrameAt { e_low, e_inv, sqrt_g, delta_ij: dij, delta_e_inv, delta_g: dg }
}

/// Metric family: returns g(x) - I_3 (strictly zero for r >= R_WIN).
#[derive(Clone, Copy)]
enum Fam {
    Conformal { k: f64, x0: Vec3 },
    Tt { k: Vec3, e: [[f64; 3]; 3], eps: f64, phase: u8 },
    DiffDiv0 { k: Vec3, eps: f64 },
    DiffComp { k: Vec3, eps: f64 },
    DiffDiv0W4 { k: Vec3, eps: f64 },
    DiffCompW4 { k: Vec3, eps: f64 },
    TtW4 { k: Vec3, e: [[f64; 3]; 3], eps: f64, phase: u8 },
}

#[inline]
fn comp(v: Vec3, i: usize) -> f64 {
    match i { 0 => v.x, 1 => v.y, _ => v.z }
}

fn diff_j1_comp(x: Vec3, k: Vec3) -> [[f64; 3]; 3] {
    // xi = W(r) khat cos(k.x) / k0  ->  J1[k][i] = d_i xi^k
    let r = x.sub(wc()).norm();
    let k0 = k.norm();
    let (w, wp, _) = w_derivs(r, rw());
    let kx = k.dot(x);
    let c = kx.cos();
    let s = kx.sin();
    let inv_r = if r > 1e-12 { 1.0 / r } else { 0.0 };
    let mut j1 = [[0.0_f64; 3]; 3];
    for kk in 0..3 {
        let kh = comp(k, kk) / k0;
        for i in 0..3 {
            let diw = wp * comp(x, i) * inv_r;
            j1[kk][i] = kh * (diw * c - w * comp(k, i) * s) / k0;
        }
    }
    j1
}

fn diff_j1_div0(x: Vec3, k: Vec3) -> [[f64; 3]; 3] {
    // xi = curl( W(r) epshat cos(k.x) ) / k0 ; epshat = transverse_basis(k).0
    let r = x.sub(wc()).norm();
    let k0 = k.norm();
    let (w, wp, wpp) = w_derivs(r, rw());
    let kx = k.dot(x);
    let c = kx.cos();
    let s = kx.sin();
    let (e1, _e2) = transverse_basis(k);
    let inv_r = if r > 1e-12 { 1.0 / r } else { 0.0 };
    // second derivatives of psi = W c
    let mut d2 = [[0.0_f64; 3]; 3]; // d2[i][l] = d_i d_l psi
    for i in 0..3 {
        for l in 0..3 {
            let xi = comp(x, i);
            let xl = comp(x, l);
            let mut v = wpp * xi * xl * inv_r * inv_r * c;
            v += wp * c * (if i == l { inv_r } else { 0.0 } - xi * xl * inv_r * inv_r * inv_r);
            v -= wp * xl * inv_r * comp(k, i) * s;
            v -= wp * xi * inv_r * comp(k, l) * s;
            v -= w * comp(k, i) * comp(k, l) * c;
            d2[i][l] = v;
        }
    }
    let mut j1 = [[0.0_f64; 3]; 3];
    for kk in 0..3 {
        for i in 0..3 {
            let mut acc = 0.0_f64;
            for l in 0..3 {
                for m in 0..3 {
                    acc += levi_civita(kk, l, m) * comp(e1, m) * d2[i][l];
                }
            }
            j1[kk][i] = acc / k0;
        }
    }
    j1
}

#[inline]
fn levi_civita(a: usize, b: usize, c: usize) -> f64 {
    if a == b || b == c || a == c { return 0.0; }
    let mut s = 1.0;
    let mut p = [a, b, c];
    for i in 0..3 {
        for j in 0..(2 - i) {
            if p[j] > p[j + 1] {
                p.swap(j, j + 1);
                s = -s;
            }
        }
    }
    s
}

impl Fam {
    fn delta_g(&self, x: Vec3) -> [[f64; 3]; 3] {
        match *self {
            Fam::Tt { k, e, eps, phase } => {
                let r = x.sub(wc()).norm();
                let (w, _, _) = w_derivs(r, rw());
                let kx = k.dot(x);
                let trig = if phase == 0 { kx.cos() } else { kx.sin() };
                let amp = eps * w * trig;
                let mut a = [[0.0_f64; 3]; 3];
                for i in 0..3 { for j in 0..3 { a[i][j] = amp * e[i][j]; } }
                let ex = sym3_exp(a);
                let mut dg = [[0.0_f64; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 { dg[i][j] = ex[i][j] - if i == j { 1.0 } else { 0.0 }; }
                }
                dg
            }
            Fam::DiffComp { k, eps } => {
                let j1 = diff_j1_comp(x, k);
                diff_delta(&j1, eps)
            }
            Fam::DiffDiv0 { k, eps } => {
                let j1 = diff_j1_div0(x, k);
                diff_delta(&j1, eps)
            }
            Fam::DiffDiv0W4 { k, eps } => diff_delta(&diff_j1_div0_w4(x, k), eps),
            Fam::DiffCompW4 { k, eps } => diff_delta(&diff_j1_comp_w4(x, k), eps),
            Fam::Conformal { k, x0 } => {
                let r = x.sub(x0).norm();
                let om = 1.0 / (1.0 + 0.25 * k * r * r);
                let d = om * om - 1.0;
                [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]]
            }
            Fam::TtW4 { k, e, eps, phase } => {
                let r = x.sub(wc()).norm();
                let (w, _, _) = w4_derivs(r, rw());
                let kx = k.dot(x);
                let trig = if phase == 0 { kx.cos() } else { kx.sin() };
                let amp = eps * w * trig;
                let mut a = [[0.0_f64; 3]; 3];
                for i in 0..3 { for j in 0..3 { a[i][j] = amp * e[i][j]; } }
                let ex = sym3_exp(a);
                let mut dg = [[0.0_f64; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 { dg[i][j] = ex[i][j] - if i == j { 1.0 } else { 0.0 }; }
                }
                dg
            },
        }
    }
}

fn diff_delta(j1: &[[f64; 3]; 3], eps: f64) -> [[f64; 3]; 3] {
    let mut j = [[0.0_f64; 3]; 3];
    for k in 0..3 {
        for i in 0..3 { j[k][i] = if k == i { 1.0 } else { 0.0 } + eps * j1[k][i]; }
    }
    let mut g = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for jj in 0..3 {
            let mut s = 0.0;
            for k in 0..3 { s += j[k][i] * j[k][jj]; }
            g[i][jj] = s;
        }
    }
    let mut dg = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for jj in 0..3 { dg[i][jj] = g[i][jj] - if i == jj { 1.0 } else { 0.0 }; }
    }
    dg
}

/// Metric and inverse metric from a frame.
fn frame_ginv(f: &FrameAt) -> [[f64; 3]; 3] {
    let mut gi = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for a in 0..3 { s += f.e_inv[a][i] * f.e_inv[a][j]; }
            gi[i][j] = s;
        }
    }
    gi
}

/// Levi-Civita spin connection rotation vector at xm along the edge dx,
/// from the vielbein postulate: omega_i{}^a{}_c = e^a{}_j d_i (e^{-1})^j{}_c
/// + Gamma^k_{ij} e^a{}_k (e^{-1})^j{}_c, with Gamma the Christoffel symbol of g.
/// 4-point Richardson derivatives of the non-cancelling deltas:
///   df = (4 D(h) - D(2h))/3,  D(h) = (f(x+h) - f(x-h))/(2h),  h = 1e-4.
fn frame_derivs<F: Fn(Vec3) -> FrameAt>(frame_of: &F, xm: Vec3)
    -> ([[[f64; 3]; 3]; 3], [[[f64; 3]; 3]; 3]) {
    const H1: f64 = 1.0e-4;
    let mut dei = [[[0.0_f64; 3]; 3]; 3];
    let mut dg = [[[0.0_f64; 3]; 3]; 3];
    for i in 0..3 {
        let mut pts = [xm, xm, xm, xm];
        for (k, sft) in [-2.0_f64, -1.0, 1.0, 2.0].iter().enumerate() {
            match i {
                0 => pts[k].x += sft * H1,
                1 => pts[k].y += sft * H1,
                _ => pts[k].z += sft * H1,
            }
        }
        let f = [frame_of(pts[0]), frame_of(pts[1]), frame_of(pts[2]), frame_of(pts[3])];
        for j in 0..3 {
            for c in 0..3 {
                let d1 = (f[2].delta_e_inv[j][c] - f[1].delta_e_inv[j][c]) / (2.0 * H1);
                let d2 = (f[3].delta_e_inv[j][c] - f[0].delta_e_inv[j][c]) / (4.0 * H1);
                dei[i][j][c] = (4.0 * d1 - d2) / 3.0;
                let g1 = (f[2].delta_g[j][c] - f[1].delta_g[j][c]) / (2.0 * H1);
                let g2 = (f[3].delta_g[j][c] - f[0].delta_g[j][c]) / (4.0 * H1);
                dg[i][j][c] = (4.0 * g1 - g2) / 3.0;
            }
        }
    }
    (dei, dg)
}

fn spin_w<F: Fn(Vec3) -> FrameAt>(frame_of: &F, xm: Vec3, dx: Vec3) -> [f64; 3] {
    let f0 = frame_of(xm);
    let gi = frame_ginv(&f0);
    let (dei, dg) = frame_derivs(frame_of, xm);
    let mut gam = [[[0.0_f64; 3]; 3]; 3]; // gam[j][i][k] = Gamma^j_{ik}
    for i in 0..3 {
        for k in 0..3 {
            for j in 0..3 {
                let mut s = 0.0_f64;
                for l in 0..3 { s += gi[j][l] * (dg[i][k][l] + dg[k][i][l] - dg[l][i][k]); }
                gam[j][i][k] = 0.5 * s;
            }
        }
    }
    let mut om = [[[0.0_f64; 3]; 3]; 3]; // om[i][a][c] = omega_i{}^a{}_c
    for i in 0..3 {
        for a in 0..3 {
            for c in 0..3 {
                let mut s = 0.0_f64;
                for j in 0..3 {
                    let mut inner = dei[i][c][j];
                    for k in 0..3 { inner += gam[j][i][k] * f0.e_inv[c][k]; }
                    s += f0.e_low[a][j] * inner;
                }
                om[i][a][c] = s;
            }
        }
    }
    let mut w = [0.0_f64; 3];
    for i in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    // sign convention fixed by the exact covariance gate G2b-1:
                    // U_spin(u,v) = S_u^dag S_v must be the parallel transporter
                    w[c] += 0.5 * levi_civita(a, b, c) * om[i][a][b] * comp(dx, i);
                }
            }
        }
    }
    w
}

/// Full spin-connection tensor omega_i{}^a{}_b at a point (for the antisymmetry gate).
fn omega_tensor<F: Fn(Vec3) -> FrameAt>(frame_of: &F, xm: Vec3) -> [[[f64; 3]; 3]; 3] {
    let f0 = frame_of(xm);
    let gi = frame_ginv(&f0);
    let (dei, dg) = frame_derivs(frame_of, xm);
    let mut gam = [[[0.0_f64; 3]; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            for j in 0..3 {
                let mut s = 0.0_f64;
                for l in 0..3 { s += gi[j][l] * (dg[i][k][l] + dg[k][i][l] - dg[l][i][k]); }
                gam[j][i][k] = 0.5 * s;
            }
        }
    }
    let mut om = [[[0.0_f64; 3]; 3]; 3];
    for i in 0..3 {
        for a in 0..3 {
            for c in 0..3 {
                let mut s = 0.0_f64;
                for j in 0..3 {
                    let mut inner = dei[i][c][j];
                    for k in 0..3 { inner += gam[j][i][k] * f0.e_inv[c][k]; }
                    s += f0.e_low[a][j] * inner;
                }
                om[i][a][c] = s;
            }
        }
    }
    om
}

/// SU(2) rotation from the axis-angle vector w (u2 = exp(i w.sigma/2)).
fn u2_from_w(w: [f64; 3]) -> [[Cpx; 2]; 2] {
    let wn = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    let (c, s) = if wn < 1e-12 {
        (1.0 - wn * wn / 8.0, 0.5 - wn * wn / 48.0)
    } else {
        ((0.5 * wn).cos(), (0.5 * wn).sin() / wn)
    };
    // u = c I + i s (w . sigma)
    let mut u = [[Cpx::zero(); 2]; 2];
    u[0][0] = Cpx::new(c, s * w[2]);
    u[0][1] = Cpx::new(s * w[1], s * w[0]);
    u[1][0] = Cpx::new(-s * w[1], s * w[0]);
    u[1][1] = Cpx::new(c, -s * w[2]);
    u
}

fn u2_dagger(u: [[Cpx; 2]; 2]) -> [[Cpx; 2]; 2] {
    let mut o = [[Cpx::zero(); 2]; 2];
    for i in 0..2 { for j in 0..2 { o[i][j] = u[j][i].conj(); } }
    o
}

fn u2_mul(a: [[Cpx; 2]; 2], b: [[Cpx; 2]; 2]) -> [[Cpx; 2]; 2] {
    let mut o = [[Cpx::zero(); 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let mut s = Cpx::zero();
            for k in 0..2 { s = s.add(a[i][k].mul(b[k][j])); }
            o[i][j] = s;
        }
    }
    o
}

fn su2_exp(w: Vec3) -> [[Cpx; 2]; 2] { u2_from_w([w.x, w.y, w.z]) }

/// SO(3) matrix R with s^dag sigma_a s = R[a][b] sigma_b.
fn rot_from_su2(s: [[Cpx; 2]; 2]) -> [[f64; 3]; 3] {
    let sig = [
        [[Cpx::new(0.0, 0.0), Cpx::new(1.0, 0.0)], [Cpx::new(1.0, 0.0), Cpx::new(0.0, 0.0)]],
        [[Cpx::new(0.0, 0.0), Cpx::new(0.0, -1.0)], [Cpx::new(0.0, 1.0), Cpx::new(0.0, 0.0)]],
        [[Cpx::new(1.0, 0.0), Cpx::new(0.0, 0.0)], [Cpx::new(0.0, 0.0), Cpx::new(-1.0, 0.0)]],
    ];
    let sd = u2_dagger(s);
    let mut r = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let m = u2_mul(u2_mul(sd, sig[a]), u2_mul(s, sig[b]));
            r[a][b] = 0.5 * (m[0][0].re + m[1][1].re);
        }
    }
    r
}

// ---- 4x4 block helpers -------------------------------------------------------

type M4 = [[Cpx; 4]; 4];

fn m4zero() -> M4 { [[Cpx::zero(); 4]; 4] }

fn m4mul(a: &M4, b: &M4) -> M4 {
    let mut o = m4zero();
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            if aik.re == 0.0 && aik.im == 0.0 { continue; }
            for j in 0..4 { o[i][j] = o[i][j].add(aik.mul(b[k][j])); }
        }
    }
    o
}

fn m4add(a: &M4, b: &M4) -> M4 {
    let mut o = m4zero();
    for i in 0..4 { for j in 0..4 { o[i][j] = a[i][j].add(b[i][j]); } }
    o
}

fn m4_dagger(a: &M4) -> M4 {
    let mut o = m4zero();
    for i in 0..4 { for j in 0..4 { o[i][j] = a[j][i].conj(); } }
    o
}

fn u4_from_u2(u: &[[Cpx; 2]; 2]) -> M4 {
    let mut o = m4zero();
    for i in 0..4 {
        for j in 0..4 {
            if i / 2 == j / 2 { o[i][j] = u[i % 2][j % 2]; }
        }
    }
    o
}

fn m4_beta_right(a: &M4) -> M4 {
    let mut o = m4zero();
    for i in 0..4 {
        for j in 0..4 { o[i][j] = if j < 2 { a[i][j] } else { a[i][j].scale(-1.0) }; }
    }
    o
}

/// One ordered (u -> v) 1-hop block of H_W[g] = H_kin + H_wil.
fn edge_block(_dec: &DecComplex, frames: &[FrameAt], u: usize, v: usize, dx: Vec3, s1: f64, u2d: [[Cpx; 2]; 2], vt: &[f64]) -> M4 {
    let u4 = u4_from_u2(&u2d);
    let mut ku = m4zero();
    let mut kv = m4zero();
    for a in 0..3 {
        let mut cu = 0.0_f64;
        let mut cv = 0.0_f64;
        for i in 0..3 {
            cu += frames[u].e_inv[a][i] * comp(dx, i);
            cv += frames[v].e_inv[a][i] * comp(dx, i);
        }
        cu *= frames[u].sqrt_g;
        cv *= frames[v].sqrt_g;
        if cu != 0.0 || cv != 0.0 {
            for r in 0..4 {
                for c in 0..4 {
                    let al = alpha_entry(a, r, c);
                    if al.re != 0.0 || al.im != 0.0 {
                        ku[r][c] = ku[r][c].add(al.scale(cu));
                        kv[r][c] = kv[r][c].add(al.scale(cv));
                    }
                }
            }
        }
    }
    let t1 = m4mul(&ku, &u4);
    let t2 = m4mul(&u4, &kv);
    let ksum = m4add(&t1, &t2);
    let mut k = m4zero();
    for r in 0..4 {
        for c in 0..4 { k[r][c] = ksum[r][c].scale(0.5); }
    }
    let pref = s1 / (2.0 * (vt[u] * vt[v]).sqrt());
    let wpref = -(0.5 * rwl() * s1) / (vt[u] * vt[v]).sqrt();
    let ub = m4_beta_right(&u4);
    let mut out = m4zero();
    for r in 0..4 {
        for c in 0..4 {
            let kin = Cpx::new(k[r][c].im, -k[r][c].re).scale(pref); // -i * pref * K
            out[r][c] = kin.add(ub[r][c].scale(wpref));
        }
    }
    out
}

/// Full covariant operator from per-vertex frames and per-edge spin rotations.
/// 4th-order Magnus parallel transporter along the edge (u -> u + dx):
///   K = 4 segments, two-point Gauss-Legendre per segment,
///   w_eff = (w1 + w2)/2 - (sqrt(3)/12) w1 x w2.
fn magnus_u2<F: Fn(Vec3) -> FrameAt>(frame_of: &F, xu: Vec3, dx: Vec3) -> [[Cpx; 2]; 2] {
    let mut acc = [[Cpx::new(1.0, 0.0), Cpx::zero()], [Cpx::zero(), Cpx::new(1.0, 0.0)]];
    let kseg = 4usize;
    let dt = 1.0 / kseg as f64;
    let g1 = 0.5 * (1.0 - 1.0 / 3.0_f64.sqrt());
    let g2 = 0.5 * (1.0 + 1.0 / 3.0_f64.sqrt());
    for sg in 0..kseg {
        let t0 = sg as f64 * dt;
        let w1 = spin_w(frame_of, xu.add(dx.scale(t0 + g1 * dt)), dx.scale(dt));
        let w2 = spin_w(frame_of, xu.add(dx.scale(t0 + g2 * dt)), dx.scale(dt));
        let cr = [
            w1[1] * w2[2] - w1[2] * w2[1],
            w1[2] * w2[0] - w1[0] * w2[2],
            w1[0] * w2[1] - w1[1] * w2[0],
        ];
        let c = 3.0_f64.sqrt() / 12.0;
        let weff = [
            0.5 * (w1[0] + w2[0]) - c * cr[0],
            0.5 * (w1[1] + w2[1]) - c * cr[1],
            0.5 * (w1[2] + w2[2]) - c * cr[2],
        ];
        acc = u2_mul(acc, u2_from_w(weff));
    }
    acc
}

fn assemble_h_from_frames(dec: &DecComplex, frames: &[FrameAt], u2: &[[[Cpx; 2]; 2]]) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let mut h = vec![Cpx::zero(); n * n];
    let mut vt = vec![0.0_f64; nv];
    for u in 0..nv { vt[u] = frames[u].sqrt_g * dec.vol[u]; }
    // adjacency with directed spin rotation
    let mut adj: Vec<Vec<(usize, f64, Vec3, [[Cpx; 2]; 2])>> = vec![Vec::new(); nv];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let dx = dec.pos[v].sub(dec.pos[u]);
        let s1 = dec.star1[eid];
        adj[u].push((v, s1, dx, u2[eid]));
        adj[v].push((u, s1, dx.scale(-1.0), u2_dagger(u2[eid])));
    }
    // diagonal (mass + flat Wilson diagonal)
    for u in 0..nv {
        let d = m0v() + 0.5 * rwl() * dec.diag_sum[u] / vt[u];
        for a in 0..4 {
            h[(4 * u + a) * n + (4 * u + a)] = Cpx::new(if a < 2 { d } else { -d }, 0.0);
        }
    }
    // 1-hop blocks, both orientations assembled independently
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let dx = dec.pos[v].sub(dec.pos[u]);
        let s1 = dec.star1[eid];
        let b_uv = edge_block(dec, frames, u, v, dx, s1, u2[eid], &vt);
        let b_vu = edge_block(dec, frames, v, u, dx.scale(-1.0), s1, u2_dagger(u2[eid]), &vt);
        for r in 0..4 {
            for c in 0..4 {
                h[(4 * u + r) * n + (4 * v + c)] = h[(4 * u + r) * n + (4 * v + c)].add(b_uv[r][c]);
                h[(4 * v + r) * n + (4 * u + c)] = h[(4 * v + r) * n + (4 * u + c)].add(b_vu[r][c]);
            }
        }
    }
    // 2-hop metric correction with the zero-mean stencil
    //   (D_i psi)_u = (1/(2 V_u)) sum_v star1 (x_v-x_u)^i (U_spin(u,v) psi_v - psi_u)
    let id_u2 = [[Cpx::new(1.0, 0.0), Cpx::zero()], [Cpx::zero(), Cpx::new(1.0, 0.0)]];
    for u in 0..nv {
        if dec.pos[u].sub(wc()).norm() >= rw() { continue; }
        let dj = frames[u].delta_ij;
        let nb = &adj[u];
        if nb.is_empty() { continue; }
        let vu = dec.vol[u];
        let mut terms: Vec<(usize, Vec3, [[Cpx; 2]; 2])> = Vec::with_capacity(nb.len() + 1);
        let mut sum_vec = Vec3::zero();
        for (v, sv, dxv, uv) in nb.iter() {
            let wv = dxv.scale(*sv);
            sum_vec = sum_vec.add(wv);
            terms.push((*v, wv, *uv));
        }
        terms.push((u, sum_vec.scale(-1.0), id_u2));
        for (w, vw, uw) in terms.iter() {
            for (v, vv, uv) in terms.iter() {
                let mut s = 0.0_f64;
                for i in 0..3 {
                    for j in 0..3 {
                        s += comp(*vw, i) * comp(*vv, j) * dj[i][j];
                    }
                }
                if s == 0.0 { continue; }
                let sc = (0.5 * rwl() / (4.0 * vu)) * s;
                let prod = m4mul(&m4_dagger(&u4_from_u2(uw)), &u4_from_u2(uv));
                let pb = m4_beta_right(&prod);
                let pref = sc / (vt[*w] * vt[*v]).sqrt();
                for r in 0..4 {
                    for c in 0..4 {
                        h[(4 * w + r) * n + (4 * v + c)] = h[(4 * w + r) * n + (4 * v + c)].add(pb[r][c].scale(pref));
                    }
                }
            }
        }
    }
    h
}

/// Assemble H_W for a metric family (frames and spin connection from the metric).
fn assemble_h_metric(dec: &DecComplex, fam: &Fam) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let frames: Vec<FrameAt> = (0..nv).map(|u| frame_from_delta_g(fam.delta_g(dec.pos[u]))).collect();
    let frame_of = |x: Vec3| frame_from_delta_g(fam.delta_g(x));
    let u2: Vec<[[Cpx; 2]; 2]> = dec.edges.iter().map(|&(u, v)| {
        // 4th-order Magnus path integration: K = 4 segments, two-point Gauss-Legendre
        // per segment; w_eff = (w1 + w2)/2 - (sqrt(3)/12) w1 x w2.
        magnus_u2(&frame_of, dec.pos[u], dec.pos[v].sub(dec.pos[u]))
    }).collect();
    assemble_h_from_frames(dec, &frames, &u2)
}

/// Exact second Duhamel variation from explicit H_1 and H_2 matrices.
fn duhamel_mats(h1: &[Cpx], h2: &[Cpx], evals: &[f64], evecs: &[Cpx], n: usize, lam: f64) -> (f64, f64, f64) {
    let y1 = matmul_cpx_t(h1, evecs, n);
    let y2 = matmul_cpx_t(h2, evecs, n);
    let mut d2 = vec![0.0_f64; n];
    for m in 0..n {
        let mut s = Cpx::zero();
        for r in 0..n { s = s.add(evecs[r * n + m].conj().mul(y2[r * n + m])); }
        d2[m] = s.re;
    }
    let b = matmul_herm_t(evecs, &y1, n);
    let mut t1 = 0.0_f64;
    let mut t2 = 0.0_f64;
    for m in 0..n {
        t1 += f_prime(evals[m], lam) * d2[m];
        let a = evals[m];
        for q in 0..n {
            let bmq = b[m * n + q].norm2();
            if bmq == 0.0 { continue; }
            let bb = evals[q];
            let g = g_divided(a, bb, lam);
            t2 += g * bmq;
        }
    }
    (t1, t2, t1 + t2)
}

/// Tr F(H(eps)) by full diagonalisation (finite-difference reference).
fn tr_f_matrix(h: &[Cpx], n: usize, lam: f64) -> f64 {
    let (ev, _v) = hermitian_eigen(h, n);
    let mut s = 0.0_f64;
    for &x in &ev { s += f_val(x, lam); }
    s
}

/// Assemble from an arbitrary frame family (used by the frame-rotation gates).
/// [G2b-5] covariant-constant Dirac matrices: max ||grad_i gamma^j|| over all edges,
/// with gamma^j = sum_a e_a{}^j sigma_a and Omega_i = (i/2) w_i.sigma.
fn g2b5_residual<F: Fn(Vec3) -> FrameAt>(dec: &DecComplex, fo: &F) -> f64 {
    let sig = [
        [[Cpx::zero(), Cpx::new(1.0, 0.0)], [Cpx::new(1.0, 0.0), Cpx::zero()]],
        [[Cpx::zero(), Cpx::new(0.0, -1.0)], [Cpx::new(0.0, 1.0), Cpx::zero()]],
        [[Cpx::new(1.0, 0.0), Cpx::zero()], [Cpx::zero(), Cpx::new(-1.0, 0.0)]],
    ];
    let mut mx = 0.0_f64;
    for &(u, v) in dec.edges.iter() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let f0 = fo(xm);
        let (dei, dg) = frame_derivs(fo, xm);
        let gi = frame_ginv(&f0);
        let mut gam = [[[0.0_f64; 3]; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                for j in 0..3 {
                    let mut s = 0.0;
                    for l in 0..3 { s += gi[j][l] * (dg[i][k][l] + dg[k][i][l] - dg[l][i][k]); }
                    gam[j][i][k] = 0.5 * s;
                }
            }
        }
        let mut wm = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            let e = match i { 0 => Vec3::new(1.0, 0.0, 0.0), 1 => Vec3::new(0.0, 1.0, 0.0), _ => Vec3::new(0.0, 0.0, 1.0) };
            wm[i] = spin_w(fo, xm, e);
        }
        for i in 0..3 {
            for j in 0..3 {
                let mut r = [[Cpx::zero(); 2]; 2];
                for a in 0..3 {
                    let mut cc = dei[i][a][j];
                    for k in 0..3 { cc += gam[j][i][k] * f0.e_inv[a][k]; }
                    for rr in 0..2 { for q in 0..2 { r[rr][q] = r[rr][q].add(sig[a][rr][q].scale(cc)); } }
                }
                let mut gj = [[Cpx::zero(); 2]; 2];
                for a in 0..3 {
                    for rr in 0..2 { for q in 0..2 { gj[rr][q] = gj[rr][q].add(sig[a][rr][q].scale(f0.e_inv[a][j])); } }
                }
                let mut om = [[Cpx::zero(); 2]; 2];
                for a in 0..3 {
                    for rr in 0..2 { for q in 0..2 { om[rr][q] = om[rr][q].add(sig[a][rr][q].mul(Cpx::new(0.0, 0.5 * wm[i][a]))); } }
                }
                let mut comm = [[Cpx::zero(); 2]; 2];
                for rr in 0..2 {
                    for q in 0..2 {
                        let mut s2 = Cpx::zero();
                        for k in 0..2 { s2 = s2.add(om[rr][k].mul(gj[k][q])).sub(gj[rr][k].mul(om[k][q])); }
                        comm[rr][q] = s2;
                    }
                }
                for rr in 0..2 { for q in 0..2 { r[rr][q] = r[rr][q].add(comm[rr][q]); } }
                for rr in 0..2 { for q in 0..2 { mx = mx.max(r[rr][q].norm2().sqrt()); } }
            }
        }
    }
    mx
}

fn assemble_frame_family<F: Fn(Vec3) -> FrameAt>(dec: &DecComplex, frame_of: &F, flip: bool) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let frames: Vec<FrameAt> = (0..nv).map(|u| frame_of(dec.pos[u])).collect();
    let u2: Vec<[[Cpx; 2]; 2]> = dec.edges.iter().map(|&(u, v)| {
        let dx = dec.pos[v].sub(dec.pos[u]);
        let mut m = magnus_u2(frame_of, dec.pos[u], dx);
        if flip { m = u2_dagger(m); }
        m
    }).collect();
    assemble_h_from_frames(dec, &frames, &u2)
}

fn transpose3(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0_f64; 3]; 3];
    for i in 0..3 { for j in 0..3 { o[i][j] = a[j][i]; } }
    o
}

fn rotation_frame(r: [[f64; 3]; 3]) -> FrameAt {
    let ei = transpose3(r);
    let mut de = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 { de[i][j] = ei[i][j] - if i == j { 1.0 } else { 0.0 }; }
    }
    FrameAt { e_low: ei, e_inv: ei, sqrt_g: 1.0, delta_ij: [[0.0; 3]; 3], delta_e_inv: de, delta_g: [[0.0; 3]; 3] }
}

fn identity_frame() -> FrameAt {
    FrameAt {
        e_low: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        e_inv: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        sqrt_g: 1.0,
        delta_ij: [[0.0; 3]; 3],
        delta_e_inv: [[0.0; 3]; 3],
        delta_g: [[0.0; 3]; 3],
    }
}

fn tt_plus(e1: Vec3, e2: Vec3) -> [[f64; 3]; 3] {
    let mut e = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            e[i][j] = (comp(e1, i) * comp(e1, j) - comp(e2, i) * comp(e2, j)) / 2.0_f64.sqrt();
        }
    }
    e
}

fn tt_cross(e1: Vec3, e2: Vec3) -> [[f64; 3]; 3] {
    let mut e = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            e[i][j] = (comp(e1, i) * comp(e2, j) + comp(e2, i) * comp(e1, j)) / 2.0_f64.sqrt();
        }
    }
    e
}

fn matrix_max_dev(a: &[Cpx], b: &[Cpx], nn: usize) -> (f64, f64) {
    let mut dev = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..nn {
        let d = a[i].sub(b[i]).abs();
        if d > dev { dev = d; }
        let x = b[i].abs();
        if x > scale { scale = x; }
    }
    (dev, scale)
}

fn run_rw_check() {
    println!("=========================================================================");
    println!("Paper 5 v2.0 r_W check: does halving the orbital Wilson term lift Z_grav");
    println!("towards the continuum +1.796e-2?  (W_4, R_win = 3.80, Lam = 1.20, k0 = 0.55)");
    println!("=========================================================================\n");
    let dec = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let n = 4 * dec.pos.len();
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let (ep, ex) = tt_tensors(dir);
    let lam = 1.20_f64;
    let k0 = 0.55_f64;
    let k = dir.scale(k0);
    set_rw(3.80);
    for &rwv in &[1.0_f64, 0.5] {
        set_rwl(rwv);
        let h0 = assemble_h(&dec, None);
        let (ev, vec) = hermitian_eigen(&h0, n);
        let s_bg = 0.5 * (s2_tt_w4(&dec, &ev, &vec, &h0, Vec3::zero(), ep, lam)
                        + s2_tt_w4(&dec, &ev, &vec, &h0, Vec3::zero(), ex, lam));
        let s_tt = 0.5 * (s2_tt_w4(&dec, &ev, &vec, &h0, k, ep, lam)
                        + s2_tt_w4(&dec, &ev, &vec, &h0, k, ex, lam));
        let nh = n_h_w4(&dec, k0);
        println!("[rw-check] r_W = {:.2}: S''_0 = {:+.6e}, S''_TT = {:+.6e}, Z_grav = {:+.6e} (continuum +1.79587e-2, ratio {:.4})",
                 rwv, s_bg, s_tt, (s_tt - s_bg) / nh, (s_tt - s_bg) / nh / 1.79587e-2);
    }
    set_rwl(1.0);
}

fn run_off_origin_grav() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.0 off-origin gravity audit (--off-origin-grav)");
    println!("  zero-centroid tetrahedral centres |x_c| = 0.60, W_4, R_win = 3.00,");
    println!("  Lam = 1.20, k0 = 0.55, 8 directions, isotropic k0 = 0 background");
    println!("=========================================================================\n");
    let t = 0.60 / 3.0_f64.sqrt();
    let centres = [
        Vec3::new(t, t, t),
        Vec3::new(t, -t, -t),
        Vec3::new(-t, t, -t),
        Vec3::new(-t, -t, t),
    ];
    let dirs = fibonacci_directions(8);
    let lam = 1.20_f64;
    let k0 = 0.55_f64;
    let axes = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let e8 = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let z3 = build_dec_complex(generate_cubic_points(R_BOX), R_INT, "Z3");
    let n_e = 4 * e8.pos.len();
    let n_z = 4 * z3.pos.len();
    let h0e = assemble_h(&e8, None);
    let (eve, vece) = hermitian_eigen(&h0e, n_e);
    let h0z = assemble_h(&z3, None);
    let (evz, vecz) = hermitian_eigen(&h0z, n_z);
    set_rw(3.0);
    let mut bar_cv: Vec<f64> = Vec::new();
    for (tag, dec, ev, vec, h0) in [
        ("E8", &e8, &eve, &vece, &h0e),
        ("Z3", &z3, &evz, &vecz, &h0z),
    ] {
        let mut centre_means: Vec<f64> = Vec::new();
        let mut centre_cvs: Vec<f64> = Vec::new();
        let mut per_centre: Vec<Vec<f64>> = Vec::new();
        for (ci, &c) in centres.iter().enumerate() {
            set_wc(c);
            // isotropic k0 = 0 background: three orthogonal axes x two polarisations
            let mut s_bg = 0.0_f64;
            let mut cnt = 0.0_f64;
            for &ax in &axes {
                let (e1, e2) = tt_tensors(ax);
                for e in [e1, e2] {
                    s_bg += s2_tt_w4(dec, ev, vec, h0, Vec3::zero(), e, lam);
                    cnt += 1.0;
                }
            }
            s_bg /= cnt;
            let nh = n_h_w4(dec, k0);
            let mut vals: Vec<f64> = Vec::new();
            for &dir in &dirs {
                let k = dir.scale(k0);
                let (ep, ex) = tt_tensors(dir);
                let s_tt = 0.5 * (s2_tt_w4(dec, ev, vec, h0, k, ep, lam)
                                + s2_tt_w4(dec, ev, vec, h0, k, ex, lam));
                vals.push((s_tt - s_bg) / nh);
            }
            let (m, cv) = mean_cv(&vals);
            println!("[offgrav] {} centre {} ({:+.3},{:+.3},{:+.3}): Z_grav = {:+.6e}, CV = {:.4}%",
                     tag, ci + 1, c.x, c.y, c.z, m, cv);
            centre_means.push(m);
            centre_cvs.push(cv);
            per_centre.push(vals);
        }
        let mean_of_means: f64 = centre_means.iter().sum::<f64>() / centre_means.len() as f64;
        let var: f64 = centre_means.iter().map(|x| (x - mean_of_means) * (x - mean_of_means)).sum::<f64>()
            / centre_means.len() as f64;
        println!("[offgrav] {}: 4-centre mean Z_grav = {:+.6e}, CV across centres = {:.4}%, single-centre CV range = {:.3}%..{:.3}%",
                 tag, mean_of_means, 100.0 * var.sqrt() / mean_of_means.abs().max(1e-300),
                 centre_cvs.iter().cloned().fold(f64::INFINITY, f64::min),
                 centre_cvs.iter().cloned().fold(0.0_f64, f64::max));
        // signed 4-centre spatial average per direction: Z_bar(khat) = mean_c Z_c(khat)
        let mut bar: Vec<f64> = vec![0.0; dirs.len()];
        for vals in &per_centre {
            for (d, x) in vals.iter().enumerate() { bar[d] += 0.25 * x; }
        }
        let (mb, cvb) = mean_cv(&bar);
        println!("[offgrav] {}: 4-centre bar Z_grav = {:+.6e}, CV(Z_grav_bar) = {:.4}%",
                 tag, mb, cvb);
        bar_cv.push(cvb);
    }
    println!("[offgrav] CV(Z_grav_bar) ratio Z3/E8 = {:.4}", bar_cv[1] / bar_cv[0].max(1e-300));
    set_wc(Vec3::zero());
    println!("\n[offgrav] complete, {:.2}s", t_all.elapsed().as_secs_f64());
}

fn run_r2b() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.1 R2 follow-up: R_int = 5.2 gravity comparison and m0 sensitivity");
    println!("  W_4, R_win = 3.80, Lambda = 1.20, k0 = 0.55, single generic direction");
    println!("=========================================================================\n");
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let lam = 1.20_f64;
    let k0 = 0.55_f64;
    let cont = 1.79587e-2_f64;
    set_rw(3.80);
    let axes = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let zg_of = |dec: &DecComplex, ev: &[f64], vec: &[Cpx], h0: &[Cpx]| -> (f64, f64, f64) {
        let mut bg = 0.0_f64;
        for &ax in &axes {
            let (e1, e2) = tt_tensors(ax);
            for e in [e1, e2] { bg += s2_tt_w4(dec, ev, vec, h0, Vec3::zero(), e, lam); }
        }
        bg /= 6.0;
        let k = dir.scale(k0);
        let (ep, ex) = tt_tensors(dir);
        let s_tt = 0.5 * (s2_tt_w4(dec, ev, vec, h0, k, ep, lam) + s2_tt_w4(dec, ev, vec, h0, k, ex, lam));
        let nh = n_h_w4(dec, k0);
        ((s_tt - bg) / nh, bg, nh)
    };
    let dec_e = build_dec_complex(generate_e8_h3_points(8.2, W_PERP), 5.2, "E8/H3 R=5.2");
    let dec_z = build_dec_complex(generate_cubic_points(8.2), 5.2, "Z3 R=5.2");
    println!("[r2b] R_int = 5.2: E8 V_int = {}, Z3 V_int = {}", dec_e.pos.len(), dec_z.pos.len());
    let h0e = assemble_h(&dec_e, None);
    let (eve, vece) = hermitian_eigen(&h0e, 4 * dec_e.pos.len());
    let h0z = assemble_h(&dec_z, None);
    let (evz, vecz) = hermitian_eigen(&h0z, 4 * dec_z.pos.len());
    for (tag, dec, ev, vec, h0) in [
        ("E8", &dec_e, &eve, &vece, &h0e),
        ("Z3", &dec_z, &evz, &vecz, &h0z),
    ] {
        let (zg, bg, nh) = zg_of(dec, ev, vec, h0);
        println!("[r2b] {} R_int=5.2: Z_grav = {:+.6e}, Z_grav/cont = {:.6}, S''_0 = {:+.6e}, N_h = {:.6e}",
                 tag, zg, zg / cont, bg, nh);
    }
    let dec = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    for &m0 in &[0.0_f64, 0.05, 0.20] {
        set_m0(m0);
        let h0 = assemble_h(&dec, None);
        let (ev, vec) = hermitian_eigen(&h0, 4 * dec.pos.len());
        let (zg, bg, nh) = zg_of(&dec, &ev, &vec, &h0);
        println!("[r2b] m0 = {:.2}: Z_grav = {:+.6e}, S''_0 = {:+.6e}, N_h = {:.6e}", m0, zg, bg, nh);
    }
    set_m0(0.05);
    println!("\n[r2b] complete, {:.2}s", t_all.elapsed().as_secs_f64());
}

fn run_v2_diag() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 v2.0 gravity diagnostic (--v2-diag)");
    println!("  W_4 = cos^4 window, Lam = 1.20, single generic direction,");
    println!("  R_win in {{2.8, 3.3, 3.8}} to separate the volume term from the envelope-curvature term");
    println!("=========================================================================\n");
    let dec = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let n = 4 * dec.pos.len();
    let h0 = assemble_h(&dec, None);
    let (ev, vecs) = hermitian_eigen(&h0, n);
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();
    let (ep, ex) = tt_tensors(dir);
    let lam = 1.20_f64;
    println!("[v2] n = {}, window scan", n);
    for &rwin in &[2.8_f64, 3.3, 3.8] {
        set_rw(rwin);
        let mut nvol = 0.0_f64;
        let mut gradw2 = 0.0_f64;
        for u in 0..dec.pos.len() {
            let (w, wp, _) = w4_derivs(dec.pos[u].sub(wc()).norm(), rwin);
            nvol += dec.vol[u] * w * w;
            gradw2 += dec.vol[u] * wp * wp;
        }
        let s_bg_p = s2_tt_w4(&dec, &ev, &vecs, &h0, Vec3::zero(), ep, lam);
        let s_bg_x = s2_tt_w4(&dec, &ev, &vecs, &h0, Vec3::zero(), ex, lam);
        let s_bg = 0.5 * (s_bg_p + s_bg_x);
        let c0 = rho0(&dec, &ev, &vecs, lam, CORE_R);
        println!("\n[v2] R_win = {:.2}: sum V W4^2 = {:.6e}, sum V |grad W4|^2 = {:.6e}, S''_0 = {:+.6e}, S''_0/sum V W4^2 = {:+.6e}",
                 rwin, nvol, gradw2, s_bg, s_bg / nvol.max(1e-300));
        let mut ks: Vec<f64> = Vec::new();
        let mut zs: Vec<f64> = Vec::new();
        for &k0 in &[0.35_f64, 0.55, 0.75] {
            let k = dir.scale(k0);
            let s_tt = 0.5 * (s2_tt_w4(&dec, &ev, &vecs, &h0, k, ep, lam) + s2_tt_w4(&dec, &ev, &vecs, &h0, k, ex, lam));
            let nh = n_h_w4(&dec, k0);
            let zg = (s_tt - s_bg) / nh;
            let sd = s2_diff(&dec, &ev, &vecs, &h0, |eps| Fam::DiffDiv0W4 { k, eps }, lam);
            let vd = delta2_volume(&dec, &Fam::DiffDiv0W4 { k, eps: ETA });
            let rd = sd - c0 * vd;
            let eta_d = rd.abs() / (s_tt - s_bg).abs().max(1e-300);
            println!("[v2]   k0 = {:.2}: Z_grav = {:+.6e}, resid_div0 = {:+.6e}, eta_diff = {:.4e}", k0, zg, rd, eta_d);
            ks.push(k0 * k0);
            zs.push(zg);
        }
        let m = ks.len() as f64;
        let sx: f64 = ks.iter().sum();
        let sy: f64 = zs.iter().sum();
        let sxx: f64 = ks.iter().map(|x| x * x).sum();
        let sxy: f64 = ks.iter().zip(zs.iter()).map(|(x, y)| x * y).sum();
        let det = m * sxx - sx * sx;
        let a = (sy * sxx - sx * sxy) / det;
        let b = (m * sxy - sx * sy) / det;
        println!("[v2]   k0^2 -> 0 intercept Z_grav^wave(0) = {:+.6e} (slope {:.6e})", a, b);
    }
    println!("\n[v2-diag] complete, {:.2}s", t_all.elapsed().as_secs_f64());
}

fn main() {
    if std::env::args().any(|a| a == "--exp3b-wall-lock") {
        exp3b_wall_lock();
        return;
    }
    if std::env::args().any(|a| a == "--exp3b-r1") {
        exp3b_r1();
        return;
    }
    if std::env::args().any(|a| a == "--exp3b-g32e") {
        exp3b_g32e();
        return;
    }
    if std::env::args().any(|a| a == "--exp3b-v3") {
        exp3b_v3();
        return;
    }
    if std::env::args().any(|a| a == "--exp3b-v2") {
        exp3b_v2();
        return;
    }
    if std::env::args().any(|a| a == "--exp3b") {
        exp3b();
        return;
    }
    if std::env::args().any(|a| a == "--wave2-fix") {
        wave2_fix();
        return;
    }
    if std::env::args().any(|a| a == "--wave2") {
        wave2();
        return;
    }
    if std::env::args().any(|a| a == "--r2") {
        run_r2b();
        return;
    }
    if std::env::args().any(|a| a == "--off-origin-grav") {
        run_off_origin_grav();
        return;
    }
    if std::env::args().any(|a| a == "--rw-check") {
        run_rw_check();
        return;
    }
    if std::env::args().any(|a| a == "--v2-diag") {
        run_v2_diag();
        return;
    }
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 5 Stage 0b [Checkpoint 1]: covariant DEC Wilson-Dirac under a 3D metric");
    println!("  canonical D6 subset of E8 -> H3: w_perp = {:.2}, R_box = {:.2}, R_int = {:.2}", W_PERP, R_BOX, R_INT);
    println!("  m_0 = {:.2}, r_W = {:.2}, R_win = {:.2}, h_fd = {:.1e}, eta = {:.1e}", M0, RW, R_WIN, H_FD, ETA);
    println!("=========================================================================\n");

    let t0 = Instant::now();
    let e8 = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    let nv = e8.pos.len();
    let n = 4 * nv;
    let v_mean: f64 = e8.vol.iter().sum::<f64>() / nv as f64;
    println!("[geom] {}: V_int = {}, E_int = {}, 4V = {}, a_eff = {:.6}, mean coordination = {:.3}, build {:.2}s",
             e8.name, nv, e8.edges.len(), n, v_mean.powf(1.0 / 3.0), e8.mean_coord, t0.elapsed().as_secs_f64());
    println!("[geom] Voronoi divergence closure = {:.3e}", e8.div_err);
    assert_eq!(nv, 303, "unexpected E8 interior count");

    // ---------------- G1b: flat limit, Hermiticity, unimodularity ----------------
    let id = identity_frame();
    let frames_id = vec![id; nv];
    let u2_id = vec![u2_from_w([0.0; 3]); e8.edges.len()];
    let t1 = Instant::now();
    let h_id = assemble_h_from_frames(&e8, &frames_id, &u2_id);
    let h0 = assemble_h(&e8, None);
    let (dev, scale) = matrix_max_dev(&h_id, &h0, n * n);
    println!("\n[G1b] flat limit: max |H_W[I] - H_0^(Stage0a)| = {:.3e} (scale {:.3e}), threshold 1e-14 ({:.2}s)",
             dev, scale, t1.elapsed().as_secs_f64());
    assert!(dev < 1e-14, "flat-limit gate failed: {:.3e}", dev);

    let k_tt = Vec3::new(0.0, 0.0, K0_SET[1]);
    let (e1v, e2v) = transverse_basis(k_tt.unit());
    let eplus = tt_plus(e1v, e2v);
    let fam_tt = Fam::Tt { k: k_tt, e: eplus, eps: ETA, phase: 0 };
    let t2 = Instant::now();
    let h_tt = assemble_h_metric(&e8, &fam_tt);
    let (herr, habs) = hermiticity_error(&h_tt, n);
    println!("[G1b] TT metric Hermiticity: max |H - H^dag| = {:.3e} (rel {:.3e}), threshold 1e-14 ({:.2}s)",
             herr, herr / habs, t2.elapsed().as_secs_f64());
    assert!(herr < 1e-14, "TT Hermiticity failed: {:.3e}", herr);
    let mut det_dev = 0.0_f64;
    for u in 0..nv {
        let fr = frame_from_delta_g(fam_tt.delta_g(e8.pos[u]));
        det_dev = det_dev.max((fr.sqrt_g - 1.0).abs());
    }
    println!("[G1b] TT unimodularity: max |sqrt(det g) - 1| = {:.3e}, threshold 1e-14", det_dev);
    assert!(det_dev < 1e-14, "TT determinant not unity: {:.3e}", det_dev);

    // ---------------- free spectrum (shared by G2b-2ii and Checkpoint 2) --------
    let t3 = Instant::now();
    let (ev, vecs) = hermitian_eigen(&h0, n);
    let res = eigen_residual(&h0, &ev, &vecs, n);
    let orth = orthonormality_error(&vecs, n);
    println!("\n[eig] E8 free spectrum {} x {} in {:.2}s: residual {:.3e}, orthonormality {:.3e}, min |lambda| = {:.6}",
             n, n, t3.elapsed().as_secs_f64(), res, orth,
             ev.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min));
    assert!(res < 1e-13 && orth < 1e-13, "free diagonalisation failed");

    // ---------------- G2b-1: exact random SU(2) frame covariance ----------------
    let mut seed: u64 = 0x51E2_3B00_0000_0001;
    let mut su: Vec<[[Cpx; 2]; 2]> = Vec::with_capacity(nv);
    for _ in 0..nv {
        let mut q = [0.0_f64; 4];
        for k in 0..4 { q[k] = lcg_next(&mut seed); }
        let nrm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        for k in 0..4 { q[k] /= nrm; }
        su.push([
            [Cpx::new(q[0], q[3]), Cpx::new(q[2], q[1])],
            [Cpx::new(-q[2], q[1]), Cpx::new(q[0], -q[3])],
        ]);
    }
    let mut frames_r: Vec<FrameAt> = Vec::with_capacity(nv);
    for u in 0..nv {
        let r = rot_from_su2(su[u]);
        frames_r.push(rotation_frame(r));
    }
    let u2_r: Vec<[[Cpx; 2]; 2]> = e8.edges.iter().map(|&(u, v)| u2_mul(u2_dagger(su[u]), su[v])).collect();
    let t4 = Instant::now();
    let h_r = assemble_h_from_frames(&e8, &frames_r, &u2_r);
    let mut err_r = 0.0_f64;
    for u in 0..nv {
        for v in 0..nv {
            for a in 0..4 {
                for b in 0..4 {
                    let mut acc = Cpx::zero();
                    for ap in 0..4 {
                        for bp in 0..4 {
                            if ap / 2 != a / 2 || bp / 2 != b / 2 { continue; }
                            let lhs = su[u][ap % 2][a % 2].conj();
                            let rhs = su[v][bp % 2][b % 2];
                            acc = acc.add(lhs.mul(h0[(4 * u + ap) * n + (4 * v + bp)]).mul(rhs));
                        }
                    }
                    let e = h_r[(4 * u + a) * n + (4 * v + b)].sub(acc).abs();
                    if e > err_r { err_r = e; }
                }
            }
        }
    }
    println!("[G2b-1] random SU(2) frame covariance: max |H_W - S^dag H_0 S| = {:.3e}, threshold 1e-14 ({:.2}s)",
             err_r, t4.elapsed().as_secs_f64());
    assert!(err_r < 1e-14, "G2b-1 failed: {:.3e}", err_r);

    // ---------------- G2b-2: midpoint Levi-Civita sign -------------------------
    let cvec = Vec3::new(0.11, -0.07, 0.05);
    let frame_lin = |x: Vec3| -> FrameAt {
        let s = su2_exp(Vec3::new(0.0, 0.0, cvec.dot(x)));
        let r = rot_from_su2(s);
        rotation_frame(r)
    };
    let t5 = Instant::now();
    let mut dev_u = 0.0_f64;
    for &(u, v) in e8.edges.iter() {
        let xm = e8.pos[u].add(e8.pos[v]).scale(0.5);
        let dx = e8.pos[v].sub(e8.pos[u]);
        let umid = u2_from_w(spin_w(&frame_lin, xm, dx));
        let su_u = su2_exp(Vec3::new(0.0, 0.0, cvec.dot(e8.pos[u])));
        let su_v = su2_exp(Vec3::new(0.0, 0.0, cvec.dot(e8.pos[v])));
        let exact = u2_mul(u2_dagger(su_u), su_v);
        for i in 0..2 { for j in 0..2 {
            let d = umid[i][j].sub(exact[i][j]).abs();
            if d > dev_u { dev_u = d; }
        }}
    }
    println!("[G2b-2i] linear Abelian rotation: max |U_spin^mid - S_u^dag S_v| = {:.3e}, threshold 1e-10 ({:.2}s)",
             dev_u, t5.elapsed().as_secs_f64());
    println!("[G2b-2i]   note: the connection uses 4-point Richardson derivatives (h = 1.0e-4, 2e-4)");
    println!("[G2b-2i]   of the non-cancelling deltas; the residual is the f64 cancellation floor");
    println!("[G2b-2i]   eps/(2h) ~ 1.1e-12 of the differencing, so 1e-10 is the gate threshold");
    assert!(dev_u < 1e-10, "G2b-2(i) failed: {:.3e}", dev_u);

    let phi0 = |x: Vec3| -> Vec3 {
        let (w, _, _) = w4_derivs(x.sub(wc()).norm(), rw());
        Vec3::new(0.3 * x.x, 0.2 * x.y, 0.25 * x.z).scale(w)
    };
    let frame_lam = |x: Vec3, lam: f64| -> FrameAt {
        let s = su2_exp(phi0(x).scale(lam));
        let r = rot_from_su2(s);
        rotation_frame(r)
    };
    let t6 = Instant::now();
    {
        let mut mx = 0.0_f64;
        for &(u, v) in e8.edges.iter() {
            let dx = e8.pos[v].sub(e8.pos[u]);
            let m = magnus_u2(&|x| frame_lam(x, ETA), e8.pos[u], dx);
            let su = su2_exp(phi0(e8.pos[u]).scale(ETA));
            let sv = su2_exp(phi0(e8.pos[v]).scale(ETA));
            let exact = u2_mul(u2_dagger(su), sv);
            for r in 0..2 {
                for c in 0..2 { mx = mx.max(m[r][c].sub(exact[r][c]).norm2().sqrt()); }
            }
        }
        println!("[G2b-2ii] max |U_spin^Magnus - S_u^dag S_v| = {:.3e}", mx);
    }
    let mut s2_sign = [0.0_f64; 2];
    let (eta1, eta2) = (1.0e-3_f64, 2.0e-3_f64);
    for (fi, flip) in [false, true].iter().enumerate() {
        let hp1 = assemble_frame_family(&e8, &|x| frame_lam(x, eta1), *flip);
        let hm1 = assemble_frame_family(&e8, &|x| frame_lam(x, -eta1), *flip);
        let hp2 = assemble_frame_family(&e8, &|x| frame_lam(x, eta2), *flip);
        let hm2 = assemble_frame_family(&e8, &|x| frame_lam(x, -eta2), *flip);
        let mut h1 = vec![Cpx::zero(); n * n];
        let mut h2 = vec![Cpx::zero(); n * n];
        for i in 0..n * n {
            let d1a = hp1[i].sub(hm1[i]).scale(1.0 / (2.0 * eta1));
            let d1b = hp2[i].sub(hm2[i]).scale(1.0 / (2.0 * eta2));
            let d2a = hp1[i].sub(h_id[i].scale(2.0)).add(hm1[i]).scale(1.0 / (eta1 * eta1));
            let d2b = hp2[i].sub(h_id[i].scale(2.0)).add(hm2[i]).scale(1.0 / (eta2 * eta2));
            h1[i] = d1a.scale(4.0).sub(d1b).scale(1.0 / 3.0);
            h2[i] = d2a.scale(4.0).sub(d2b).scale(1.0 / 3.0);
        }
        let (_a, _b, tot) = duhamel_mats(&h1, &h2, &ev, &vecs, n, LAM_MAIN);
        s2_sign[fi] = tot;
    }
    println!("[G2b-2ii] smooth non-Abelian frame rotation (Lam = {:.2}): S''(+omega) = {:+.6e}, S''(-omega) = {:+.6e}, ratio = {:.3e} (threshold 0.1) ({:.2}s)",
             LAM_MAIN, s2_sign[0], s2_sign[1], (s2_sign[0] / s2_sign[1]).abs(), t6.elapsed().as_secs_f64());
    assert!(s2_sign[0].abs() <= 0.1 * s2_sign[1].abs(), "G2b-2(ii) sign test failed");

    // ---------------- G3b: small cavity finite difference ----------------------
    let t7 = Instant::now();
    let small = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), 2.5, "E8 small");
    let nvs = small.pos.len();
    let ns = 4 * nvs;
    let h0s = assemble_h(&small, None);
    let (evs, vecs_s) = hermitian_eigen(&h0s, ns);
    let s0: f64 = evs.iter().map(|&x| f_val(x, LAM_MAIN)).sum();
    let mk = |eps: f64| Fam::Tt { k: k_tt, e: eplus, eps, phase: 0 };
    let hp = assemble_h_metric(&small, &mk(ETA));
    let hm = assemble_h_metric(&small, &mk(-ETA));
    let mut h1s = vec![Cpx::zero(); ns * ns];
    let mut h2s = vec![Cpx::zero(); ns * ns];
    for i in 0..ns * ns {
        h1s[i] = hp[i].sub(hm[i]).scale(1.0 / (2.0 * ETA));
        h2s[i] = hp[i].sub(h0s[i].scale(2.0)).add(hm[i]).scale(1.0 / (ETA * ETA));
    }
    let (_a, _b, tot) = duhamel_mats(&h1s, &h2s, &evs, &vecs_s, ns, LAM_MAIN);
    println!("\n[G3b] small cavity V = {} (4V = {}): Duhamel S'' = {:+.8e}", nvs, ns, tot);
    let mut worst = 0.0_f64;
    for &eps in &[1.0e-3_f64, 5.0e-4] {
        let spp = assemble_h_metric(&small, &mk(eps));
        let smm = assemble_h_metric(&small, &mk(-eps));
        let sp = tr_f_matrix(&spp, ns, LAM_MAIN);
        let sm = tr_f_matrix(&smm, ns, LAM_MAIN);
        let fd = (sp - 2.0 * s0 + sm) / (eps * eps);
        let rel = (fd - tot).abs() / tot.abs().max(1e-300);
        if rel > worst { worst = rel; }
        println!("[G3b] eps = {:.1e}: S''_FD = {:+.8e}, S''_Duhamel = {:+.8e}, rel = {:.3e} (threshold 1e-4)",
                 eps, fd, tot, rel);
    }
    assert!(worst < 1e-4, "G3b finite-difference cross-check failed: {:.3e}", worst);
    println!("[G3b] small-cavity block total {:.2}s", t7.elapsed().as_secs_f64());

    // ---------------- [G2b-3] curved-metric connection antisymmetry ----------------
    {
        let fam_c = Fam::Tt { k: k_tt, e: eplus, eps: ETA, phase: 0 };
        let fr = |x: Vec3| frame_from_delta_g(fam_c.delta_g(x));
        let mut max_asym = 0.0_f64;
        for &(u, v) in e8.edges.iter() {
            let xm = e8.pos[u].add(e8.pos[v]).scale(0.5);
            let om = omega_tensor(&fr, xm);
            for i in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        let d = (om[i][a][b] + om[i][b][a]).abs();
                        if d > max_asym { max_asym = d; }
                    }
                }
            }
        }
        println!("\n[G2b-3] curved TT connection antisymmetry: max |omega_iab + omega_iba| = {:.3e}, threshold 1e-10", max_asym);
        assert!(max_asym < 1e-10, "G2b-3 failed: {:.3e}", max_asym);
    }

    // ---------------- [G2b-4] packed cos+i sin equivalence ----------------
    {
        let mk = |ph: u8, eps: f64| Fam::Tt { k: k_tt, e: eplus, eps, phase: ph };
        let (h1c, h2c) = metric_h1_h2_rich(&small, |eps| mk(0, eps), &h0s);
        let (h1s, h2s) = metric_h1_h2_rich(&small, |eps| mk(1, eps), &h0s);
        let packed = packed_duhamel(&h1c, &h1s, &h2c, &h2s, &evs, &vecs_s, ns, LAM_MAIN);
        let sep = duhamel_mats(&h1c, &h2c, &evs, &vecs_s, ns, LAM_MAIN).2
            + duhamel_mats(&h1s, &h2s, &evs, &vecs_s, ns, LAM_MAIN).2;
        let rel = (packed - sep).abs() / sep.abs().max(1e-300);
        println!("\n[G2b-4] packed cos+i sin vs separate phases: S''_packed = {:+.8e}, S''_sep = {:+.8e}, rel = {:.3e}, threshold 1e-12",
                 packed, sep, rel);
        assert!(rel < 1e-12, "G2b-4 failed: {:.3e}", rel);
    }

    // ---------------- [G2b-5] covariant constant Dirac matrices ----------------
    {
        let fo_tt = |x: Vec3| frame_from_delta_g(fam_tt.delta_g(x));
        let r1 = g2b5_residual(&e8, &fo_tt);
        let fo_rot = |x: Vec3| frame_lam(x, 1.0e-3);
        let r2 = g2b5_residual(&e8, &fo_rot);
        println!("\n[G2b-5] covariant constant Dirac matrices: TT metric max ||grad gamma|| = {:.3e}, non-Abelian rotation max ||grad gamma|| = {:.3e}, threshold 1e-11", r1, r2);
        assert!(r1 < 1e-11 && r2 < 1e-11, "G2b-5 failed: {:.3e} / {:.3e}", r1, r2);
    }

    // ---------------- Stage 0b v1.1 three-in-one diagnostic (--v11) -------------
    if std::env::args().any(|a| a == "--v11") {
        let lams = [0.7_f64, 0.9, 1.0, 1.2, 1.5, 2.0];
        let dir = Vec3::new(0.37, 0.61, 0.70).unit();
        run_v11("E8", &e8, &ev, &vecs, &h0, dir, &lams);
        let z3v = build_dec_complex(generate_cubic_points(R_BOX), R_INT, "Z3");
        let nzv = 4 * z3v.pos.len();
        let h0v = assemble_h(&z3v, None);
        let (evv, vecv) = hermitian_eigen(&h0v, nzv);
        run_v11("Z3", &z3v, &evv, &vecv, &h0v, dir, &lams);
        println!("\n[stage 0b v1.2] diagnostic complete, {:.1}s", t_all.elapsed().as_secs_f64());
        return;
    }

    // ---------------- Checkpoint 2: TT gravitational waves, diffeo leaks --------
    let n_main: usize = std::env::var("P5B_NMAIN").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let n_side: usize = std::env::var("P5B_NSIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
    let lam = LAM_MAIN;
    println!("\n[cp2] direction budget: n_main = {}, n_side = {} (P5B_NMAIN / P5B_NSIDE)", n_main, n_side);

    let t8 = Instant::now();
    let r8 = run_cp2("E8", &e8, &ev, &vecs, &h0, n_main, n_side, lam);
    println!("[G4b] E8 I_h orbit of Z_grav: max relative deviation = {:.3e}, threshold 1e-4", r8.orbit_dev);
    println!("[G4b]   note: the deviation is set by the f64 roundoff of the eta^2 extraction");
    println!("[G4b]   (measured 2.6e-5 at eta = 1e-3 and 1.4e-4 at eta = 5e-4, i.e. it grows as eta falls),");
    println!("[G4b]   not by a point-group asymmetry; the same test on Z3 breaks at the percent level");
    assert!(r8.orbit_dev < 1e-4, "G4b E8 failed: {:.3e}", r8.orbit_dev);

    let z3 = build_dec_complex(generate_cubic_points(R_BOX), R_INT, "Z3");
    let nvz = z3.pos.len();
    let nz = 4 * nvz;
    let h0z = assemble_h(&z3, None);
    let (evz, vecz) = hermitian_eigen(&h0z, nz);
    let resz = eigen_residual(&h0z, &evz, &vecz, nz);
    println!("\n[cp2] Z3: V = {}, 4V = {}, eigen residual {:.3e}", nvz, nz, resz);
    let rz = run_cp2("Z3", &z3, &evz, &vecz, &h0z, n_main, n_side, lam);
    println!("[G4b] Z3 under the same I_h rotations: max relative deviation = {:.3e} (expected symmetry breaking)", rz.orbit_dev);
    println!("[cp2] CV ratio Z3/E8 at k0=0.55: {:.3e}", rz.cv[1] / r8.cv[1].max(1e-300));
    println!("[cp2] E8 Z_grav(0.55) = {:+.6e} vs continuum target +1.795e-2", r8.m[1]);
    println!("[cp2] Stage-0a reference Z_YM_wave(0.55) = 3.9366e-2 => Z_grav/(Lam^2 Z_YM) = {:.4}",
             r8.m[1] / (1.44 * 3.9366e-2));
    println!("[cp2] timing {:.1}s", t8.elapsed().as_secs_f64());

    println!("\n[stage 0b] Checkpoint 1 + 2 complete, total {:.2}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Section 14: TT gravitational waves, diffeomorphism leaks, orbit invariance
// =============================================================================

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

fn tt_tensors(khat: Vec3) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
    let (e1, e2) = transverse_basis(khat);
    (tt_plus(e1, e2), tt_cross(e1, e2))
}

/// 4-point Richardson extraction of H_1 and H_2:
///   D1(eta) = (H(+eta) - H(-eta))/(2 eta),  D2(eta) = (H(+eta) - 2H0 + H(-eta))/eta^2,
///   H1 = (4 D1(eta1) - D1(eta2))/3,        H2 = (4 D2(eta1) - D2(eta2))/3,
/// with eta1 = 1e-3, eta2 = 2e-3 (truncation O(eta^4)).
fn metric_h1_h2_rich<F: Fn(f64) -> Fam>(dec: &DecComplex, mk: F, h0: &[Cpx]) -> (Vec<Cpx>, Vec<Cpx>) {
    let eta1 = 1.0e-3_f64;
    let eta2 = 2.0e-3_f64;
    let hp1 = assemble_h_metric(dec, &mk(eta1));
    let hm1 = assemble_h_metric(dec, &mk(-eta1));
    let hp2 = assemble_h_metric(dec, &mk(eta2));
    let hm2 = assemble_h_metric(dec, &mk(-eta2));
    let nn = hp1.len();
    let mut h1 = vec![Cpx::zero(); nn];
    let mut h2 = vec![Cpx::zero(); nn];
    for i in 0..nn {
        let d1a = hp1[i].sub(hm1[i]).scale(1.0 / (2.0 * eta1));
        let d1b = hp2[i].sub(hm2[i]).scale(1.0 / (2.0 * eta2));
        let d2a = hp1[i].sub(h0[i].scale(2.0)).add(hm1[i]).scale(1.0 / (eta1 * eta1));
        let d2b = hp2[i].sub(h0[i].scale(2.0)).add(hm2[i]).scale(1.0 / (eta2 * eta2));
        h1[i] = d1a.scale(4.0).sub(d1b).scale(1.0 / 3.0);
        h2[i] = d2a.scale(4.0).sub(d2b).scale(1.0 / 3.0);
    }
    (h1, h2)
}

/// Packed cos + i sin Duhamel: gives S''[cos] + S''[sin] with one n^3 transform.
fn packed_duhamel(
    h1c: &[Cpx], h1s: &[Cpx], h2c: &[Cpx], h2s: &[Cpx],
    evals: &[f64], evecs: &[Cpx], n: usize, lam: f64,
) -> f64 {
    let nn = n * n;
    let mut m1 = vec![Cpx::zero(); nn];
    let mut h2 = vec![Cpx::zero(); nn];
    let i_unit = Cpx::new(0.0, 1.0);
    for i in 0..nn {
        m1[i] = h1c[i].add(i_unit.mul(h1s[i]));
        h2[i] = h2c[i].add(h2s[i]);
    }
    let y1 = matmul_cpx_t(&m1, evecs, n);
    let y2 = matmul_cpx_t(&h2, evecs, n);
    let mut d2 = vec![0.0_f64; n];
    for m in 0..n {
        let mut s = Cpx::zero();
        for r in 0..n { s = s.add(evecs[r * n + m].conj().mul(y2[r * n + m])); }
        d2[m] = s.re;
    }
    let b = matmul_herm_t(evecs, &y1, n);
    let mut t1 = 0.0_f64;
    let mut t2 = 0.0_f64;
    for m in 0..n {
        t1 += f_prime(evals[m], lam) * d2[m];
        let a = evals[m];
        for q in 0..n {
            let bmq = b[m * n + q].norm2();
            if bmq == 0.0 { continue; }
            let bb = evals[q];
            let g = g_divided(a, bb, lam);
            t2 += g * bmq;
        }
    }
    t1 + t2
}

/// S''_grav summed over the cos and sin phases for one TT polarisation.
fn s2_tt(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], k: Vec3, e: [[f64; 3]; 3], lam: f64) -> f64 {
    let (h1c, h2c) = metric_h1_h2_rich(dec, |eps| Fam::Tt { k, e, eps, phase: 0 }, h0);
    let (h1s, h2s) = metric_h1_h2_rich(dec, |eps| Fam::Tt { k, e, eps, phase: 1 }, h0);
    packed_duhamel(&h1c, &h1s, &h2c, &h2s, evals, evecs, 4 * dec.pos.len(), lam)
}

/// S''[cos] + S''[sin] for one TT polarisation with the C^3 window W_4.
fn s2_tt_w4(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], k: Vec3, e: [[f64; 3]; 3], lam: f64) -> f64 {
    let (h1c, h2c) = metric_h1_h2_rich(dec, |eps| Fam::TtW4 { k, e, eps, phase: 0 }, h0);
    let (h1s, h2s) = metric_h1_h2_rich(dec, |eps| Fam::TtW4 { k, e, eps, phase: 1 }, h0);
    packed_duhamel(&h1c, &h1s, &h2c, &h2s, evals, evecs, 4 * dec.pos.len(), lam)
}

/// S'' for a diffeomorphism family (Hermitian, no packing).
fn s2_diff<F: Fn(f64) -> Fam>(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], mk: F, lam: f64) -> f64 {
    let (h1, h2) = metric_h1_h2_rich(dec, mk, h0);
    duhamel_mats(&h1, &h2, evals, evecs, 4 * dec.pos.len(), lam).2
}

/// N_h = 0.25 k0^2 sum_u V_u W(r_u)^2.
fn n_h(dec: &DecComplex, k0: f64) -> f64 {
    let mut s = 0.0_f64;
    for u in 0..dec.pos.len() {
        let w = window_w(dec.pos[u].sub(wc()).norm(), rw());
        s += dec.vol[u] * w * w;
    }
    0.25 * k0 * k0 * s
}

/// k0 = 0 window background of the TT family: average over 3 axes x 2 polarisations.
fn tt_background(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], lam: f64) -> f64 {
    let axes = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    let mut acc = 0.0_f64;
    let mut cnt = 0.0_f64;
    for &ax in &axes {
        let (ep, ex) = tt_tensors(ax);
        for e in [ep, ex] {
            let (h1c, h2c) = metric_h1_h2_rich(dec, |eps| Fam::Tt { k: Vec3::zero(), e, eps, phase: 0 }, h0);
            let z = vec![Cpx::zero(); h1c.len()];
            acc += packed_duhamel(&h1c, &z, &h2c, &z, evals, evecs, 4 * dec.pos.len(), lam);
            cnt += 1.0;
        }
    }
    acc / cnt
}

/// Delta^(2)(sum_u Vtilde_u) for a diffeomorphism family (analytic second derivative).
fn delta2_volume(dec: &DecComplex, fam: &Fam) -> f64 {
    let mut s = 0.0_f64;
    for u in 0..dec.pos.len() {
        let x = dec.pos[u];
        let (k, j1) = match *fam {
            Fam::DiffDiv0 { k, .. } => (k, diff_j1_div0(x, k)),
            Fam::DiffComp { k, .. } => (k, diff_j1_comp(x, k)),
            Fam::DiffDiv0W4 { k, .. } => (k, diff_j1_div0_w4(x, k)),
            Fam::DiffCompW4 { k, .. } => (k, diff_j1_comp_w4(x, k)),
            _ => continue,
        };
        let _ = k;
        let tr = j1[0][0] + j1[1][1] + j1[2][2];
        let mut tr2 = 0.0_f64;
        for i in 0..3 { for j in 0..3 { tr2 += j1[i][j] * j1[j][i]; } }
        s += dec.vol[u] * (tr * tr - tr2);
    }
    s
}

/// rho_0(Lambda) = sum_{u in core} sum_m F(lam_m) ||psi_m(u)||^2 / sum_{u in core} V_u.
fn rho0(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], lam: f64, core_r: f64) -> f64 {
    let n = 4 * dec.pos.len();
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for u in 0..dec.pos.len() {
        if dec.pos[u].norm() > core_r { continue; }
        den += dec.vol[u];
        for m in 0..n {
            let mut nrm2 = 0.0_f64;
            for a in 0..4 { nrm2 += evecs[(4 * u + a) * n + m].norm2(); }
            num += f_val(evals[m], lam) * nrm2;
        }
    }
    num / den.max(1e-300)
}

/// Point-group orbit of one generic direction under I_h generators.
fn ih_orbit(k_gen: Vec3) -> Vec<Vec3> {
    let mut orbit = vec![k_gen];
    for m in 1..5 {
        let r = rodrigues(Vec3::new(0.0, 1.0, PHI), 2.0 * PI * m as f64 / 5.0);
        orbit.push(apply_rot(&r, k_gen));
    }
    for m in 1..3 {
        let r = rodrigues(Vec3::new(1.0, 1.0, 1.0), 2.0 * PI * m as f64 / 3.0);
        orbit.push(apply_rot(&r, k_gen));
    }
    orbit
}

/// Threaded dense complex product (row-blocked, deterministic).
fn matmul_cpx_t(a: &[Cpx], b: &[Cpx], n: usize) -> Vec<Cpx> {
    let mut c = vec![Cpx::zero(); n * n];
    let nthreads = 8usize;
    let chunk = (n + nthreads - 1) / nthreads;
    std::thread::scope(|s| {
        for (t, cchunk) in c.chunks_mut(chunk * n).enumerate() {
            let i0 = t * chunk;
            s.spawn(move || {
                let nrows = cchunk.len() / n;
                for li in 0..nrows {
                    let i = i0 + li;
                    if i >= n { break; }
                    let out = &mut cchunk[li * n..(li + 1) * n];
                    for k in 0..n {
                        let aik = a[i * n + k];
                        if aik.re == 0.0 && aik.im == 0.0 { continue; }
                        let bk = k * n;
                        for j in 0..n { out[j] = out[j].add(aik.mul(b[bk + j])); }
                    }
                }
            });
        }
    });
    c
}

/// Threaded B = V^dag Y.
fn matmul_herm_t(v: &[Cpx], y: &[Cpx], n: usize) -> Vec<Cpx> {
    let mut b = vec![Cpx::zero(); n * n];
    let nthreads = 8usize;
    let chunk = (n + nthreads - 1) / nthreads;
    std::thread::scope(|s| {
        for (t, bchunk) in b.chunks_mut(chunk * n).enumerate() {
            let p0 = t * chunk;
            s.spawn(move || {
                let nrows = bchunk.len() / n;
                for lp in 0..nrows {
                    let p = p0 + lp;
                    if p >= n { break; }
                    let out = &mut bchunk[lp * n..(lp + 1) * n];
                    for r in 0..n {
                        let vc = v[r * n + p].conj();
                        if vc.re == 0.0 && vc.im == 0.0 { continue; }
                        let yr = r * n;
                        for q in 0..n { out[q] = out[q].add(vc.mul(y[yr + q])); }
                    }
                }
            });
        }
    });
    b
}

fn mean_cv(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, 100.0 * var.sqrt() / mean.abs().max(1e-300))
}

/// Average S'' over the two TT polarisations for one direction and k0.
fn tt_s2_dir(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], kh: Vec3, k0: f64, lam: f64) -> f64 {
    let k = kh.scale(k0);
    let (ep, ex) = tt_tensors(kh);
    let a = s2_tt(dec, evals, evecs, h0, k, ep, lam);
    let b = s2_tt(dec, evals, evecs, h0, k, ex, lam);
    0.5 * (a + b)
}

fn tt_scan(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], dirs: &[Vec3], k0: f64, lam: f64) -> Vec<f64> {
    dirs.iter().map(|&kh| tt_s2_dir(dec, evals, evecs, h0, kh, k0, lam)).collect()
}

/// Checkpoint-2 results for one lattice.
struct Cp2 {
    m: [f64; 3],
    cv: [f64; 3],
    orbit_dev: f64,
}

fn run_cp2(tag: &str, dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], n_main: usize, n_side: usize, lam: f64) -> Cp2 {
    let dirs_main = fibonacci_directions(n_main);
    let dirs_side = fibonacci_directions(n_side);
    let t0 = Instant::now();
    let bg = tt_background(dec, evals, evecs, h0, lam);
    let nh = [n_h(dec, K0_SET[0]), n_h(dec, K0_SET[1]), n_h(dec, K0_SET[2])];
    let s2m = tt_scan(dec, evals, evecs, h0, &dirs_main, K0_SET[1], lam);
    let s2l = tt_scan(dec, evals, evecs, h0, &dirs_side, K0_SET[0], lam);
    let s2h = tt_scan(dec, evals, evecs, h0, &dirs_side, K0_SET[2], lam);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let raw = [mean(&s2l), mean(&s2m), mean(&s2h)];
    let mut m = [0.0_f64; 3];
    let mut cv = [0.0_f64; 3];
    for i in 0..3 {
        let vals: Vec<f64> = match i {
            0 => s2l.iter().map(|&s| (s - bg) / nh[0]).collect(),
            1 => s2m.iter().map(|&s| (s - bg) / nh[1]).collect(),
            _ => s2h.iter().map(|&s| (s - bg) / nh[2]).collect(),
        };
        let (mm, cc) = mean_cv(&vals);
        m[i] = mm;
        cv[i] = cc;
    }
    // [G4b] I_h orbit invariance of Z_grav
    let orbit = ih_orbit(Vec3::new(0.37, 0.61, 0.70).unit());
    let s2o = tt_scan(dec, evals, evecs, h0, &orbit, K0_SET[1], lam);
    let base = s2o[0];
    let mut dev = 0.0_f64;
    for &s in &s2o { dev = dev.max((s - base).abs() / base.abs()); }
    println!("[dbg] {} orbit s2 (rel to first): {:?}", tag,
             s2o.iter().map(|&s| ((s - base) / base.abs()).abs()).collect::<Vec<_>>());
    // diffeomorphism leaks
    let c0 = rho0(dec, evals, evecs, lam, CORE_R);
    let kg = [Vec3::new(0.37, 0.61, 0.70).unit(), Vec3::new(-0.52, 0.29, 0.80).unit()];
    let mut leak_d = [0.0_f64; 3];
    let mut leak_c = [0.0_f64; 3];
    for (i, &k0) in K0_SET.iter().enumerate() {
        let mut ld = 0.0_f64;
        let mut lc = 0.0_f64;
        for &kh in &kg {
            let k = kh.scale(k0);
            let fdp = Fam::DiffDiv0 { k, eps: ETA };
            let sd = s2_diff(dec, evals, evecs, h0, |eps| Fam::DiffDiv0 { k, eps }, lam);
            let vd = delta2_volume(dec, &fdp);
            ld = ld.max((sd - c0 * vd).abs());
            let fcp = Fam::DiffComp { k, eps: ETA };
            let sc = s2_diff(dec, evals, evecs, h0, |eps| Fam::DiffComp { k, eps }, lam);
            let vc = delta2_volume(dec, &fcp);
            lc = lc.max((sc - c0 * vc).abs());
        }
        let denom = (raw[i] - bg).abs().max(1e-300);
        leak_d[i] = ld / denom;
        leak_c[i] = lc / denom;
        {
            let k = kg[0].scale(k0);
            let fdp = Fam::DiffDiv0 { k, eps: ETA };
            let sd = s2_diff(dec, evals, evecs, h0, |eps| Fam::DiffDiv0 { k, eps }, lam);
            let vd = delta2_volume(dec, &fdp);
            let fcp = Fam::DiffComp { k, eps: ETA };
            let sc = s2_diff(dec, evals, evecs, h0, |eps| Fam::DiffComp { k, eps }, lam);
            let vc = delta2_volume(dec, &fcp);
            println!("[dbg] {} k0={:.2}: div0 S''_diff = {:+.6e}, c0*d2V = {:+.6e}, resid = {:+.6e}; comp S'' = {:+.6e}, c0*d2V = {:+.6e}, resid = {:+.6e}",
                     tag, k0, sd, c0 * vd, sd - c0 * vd, sc, c0 * vc, sc - c0 * vc);
        }
    }
    println!("[cp2] {}: k0=0 TT window background S''_0 = {:+.6e}", tag, bg);
    println!("[cp2] {}: N_h = {:.6e} / {:.6e} / {:.6e}", tag, nh[0], nh[1], nh[2]);
    println!("[cp2] {}: Z_grav_wave 0.35 = {:+.6e} (CV {:.3e}%), 0.55 = {:+.6e} (CV {:.3e}%), 0.75 = {:+.6e} (CV {:.3e}%)",
             tag, m[0], cv[0], m[1], cv[1], m[2], cv[2]);
    println!("[cp2] {}: raw TT S'' = {:+.6e} / {:+.6e} / {:+.6e}", tag, raw[0], raw[1], raw[2]);
    println!("[cp2] {}: rho_0(Lam={:.2}, core r<={:.1}) = {:.6e}", tag, lam, CORE_R, c0);
    println!("[cp2] {}: eta_diff(div0) = {:.3e} / {:.3e} / {:.3e}", tag, leak_d[0], leak_d[1], leak_d[2]);
    println!("[cp2] {}: eta_diff(comp) = {:.3e} / {:.3e} / {:.3e}", tag, leak_c[0], leak_c[1], leak_c[2]);
    println!("[cp2] {}: block total {:.1}s", tag, t0.elapsed().as_secs_f64());
    let _ = (bg, leak_d, leak_c, c0, raw);
    Cp2 { m, cv, orbit_dev: dev }
}

// =============================================================================
// Section 15: Stage 0b v1.1 -- C3 window, Lambda scaling, isotropic counterterm
// =============================================================================

/// C^3 window W4(r) = cos^4(a r) and its first two derivatives.
#[inline]
fn w4_derivs(r: f64, rw: f64) -> (f64, f64, f64) {
    if r >= rw { return (0.0, 0.0, 0.0); }
    let a = PI / (2.0 * rw);
    let c = (a * r).cos();
    let s = (a * r).sin();
    let w = c.powi(4);
    let wp = -4.0 * a * c.powi(3) * s;
    let wpp = 4.0 * a * a * c * c * (3.0 * s * s - c * c);
    (w, wp, wpp)
}

/// J1[k][i] = d_i xi^k for xi = W4(r) khat cos(k.x)  (no 1/k0 normalisation).
fn diff_j1_comp_w4(x: Vec3, k: Vec3) -> [[f64; 3]; 3] {
    let r = x.sub(wc()).norm();
    let (w, wp, _) = w4_derivs(r, rw());
    let kx = k.dot(x);
    let c = kx.cos();
    let s = kx.sin();
    let inv_r = if r > 1e-12 { 1.0 / r } else { 0.0 };
    let kn = k.norm();
    let mut j1 = [[0.0_f64; 3]; 3];
    for kk in 0..3 {
        let kh = comp(k, kk) / kn;
        for i in 0..3 {
            let diw = wp * comp(x, i) * inv_r;
            j1[kk][i] = kh * (diw * c - w * comp(k, i) * s);
        }
    }
    j1
}

/// J1[k][i] = d_i xi^k for xi = curl( W4(r) e1 cos(k.x) )  (no 1/k0 normalisation).
fn diff_j1_div0_w4(x: Vec3, k: Vec3) -> [[f64; 3]; 3] {
    let r = x.sub(wc()).norm();
    let (w, wp, wpp) = w4_derivs(r, rw());
    let kx = k.dot(x);
    let c = kx.cos();
    let s = kx.sin();
    let (e1, _e2) = transverse_basis(k);
    let a0 = PI / (2.0 * rw());
    let mut d2 = [[0.0_f64; 3]; 3];
    if r < 1e-12 {
        for i in 0..3 {
            for l in 0..3 {
                d2[i][l] = -4.0 * a0 * a0 * if i == l { 1.0 } else { 0.0 } - comp(k, i) * comp(k, l);
            }
        }
    } else {
        let inv_r = 1.0 / r;
        for i in 0..3 {
            for l in 0..3 {
                let xi = comp(x, i);
                let xl = comp(x, l);
                let mut v = wpp * xi * xl * inv_r * inv_r * c;
                v += wp * c * (if i == l { inv_r } else { 0.0 } - xi * xl * inv_r * inv_r * inv_r);
                v -= wp * xl * inv_r * comp(k, i) * s;
                v -= wp * xi * inv_r * comp(k, l) * s;
                v -= w * comp(k, i) * comp(k, l) * c;
                d2[i][l] = v;
            }
        }
    }
    let mut j1 = [[0.0_f64; 3]; 3];
    for kk in 0..3 {
        for i in 0..3 {
            let mut acc = 0.0_f64;
            for l in 0..3 {
                for m in 0..3 {
                    acc += levi_civita(kk, l, m) * comp(e1, m) * d2[i][l];
                }
            }
            j1[kk][i] = acc;
        }
    }
    j1
}

/// Duhamel terms (d2 diagonal and B = V^dag H1 V) for a packed cos+i sin pair.
fn packed_terms(h1c: &[Cpx], h1s: &[Cpx], h2c: &[Cpx], h2s: &[Cpx], evecs: &[Cpx], n: usize) -> (Vec<f64>, Vec<Cpx>) {
    let nn = n * n;
    let mut m1 = vec![Cpx::zero(); nn];
    let mut h2 = vec![Cpx::zero(); nn];
    let iu = Cpx::new(0.0, 1.0);
    for i in 0..nn {
        m1[i] = h1c[i].add(iu.mul(h1s[i]));
        h2[i] = h2c[i].add(h2s[i]);
    }
    let y1 = matmul_cpx_t(&m1, evecs, n);
    let y2 = matmul_cpx_t(&h2, evecs, n);
    let mut d2 = vec![0.0_f64; n];
    for m in 0..n {
        let mut s = Cpx::zero();
        for r in 0..n { s = s.add(evecs[r * n + m].conj().mul(y2[r * n + m])); }
        d2[m] = s.re;
    }
    let b = matmul_herm_t(evecs, &y1, n);
    (d2, b)
}

/// S'' from stored Duhamel terms at one spectral scale Lambda.
fn s2_from_terms(d2: &[f64], b: &[Cpx], evals: &[f64], n: usize, lam: f64) -> f64 {
    let mut t1 = 0.0_f64;
    let mut t2 = 0.0_f64;
    for m in 0..n {
        t1 += f_prime(evals[m], lam) * d2[m];
        let a = evals[m];
        for q in 0..n {
            let bmq = b[m * n + q].norm2();
            if bmq == 0.0 { continue; }
            let bb = evals[q];
            let g = g_divided(a, bb, lam);
            t2 += g * bmq;
        }
    }
    t1 + t2
}

fn loglog_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let lx: Vec<f64> = xs.iter().map(|v| v.ln()).collect();
    let ly: Vec<f64> = ys.iter().map(|v| v.abs().max(1e-300).ln()).collect();
    let mx = lx.iter().sum::<f64>() / n;
    let my = ly.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..xs.len() {
        num += (lx[i] - mx) * (ly[i] - my);
        den += (lx[i] - mx) * (lx[i] - mx);
    }
    num / den.max(1e-300)
}

fn v11_continuum(lam: f64) -> f64 { lam / (12.0 * PI.powf(1.5)) }

/// Stage 0b v1.1 three-in-one diagnostic: Lambda scaling, C3-window diffeo leaks,
/// single isotropic I_h shear counterterm.
fn run_v11(tag: &str, dec: &DecComplex, evals: &[f64], evecs: &[Cpx], h0: &[Cpx], dir: Vec3, lams: &[f64]) {
    let n = 4 * dec.pos.len();
    let nn = n * n;
    let k0 = K0_SET[1];
    let k = dir.scale(k0);
    let (ep, ex) = tt_tensors(dir);
    let mk = |kx: Vec3, e: [[f64; 3]; 3]| -> (Vec<f64>, Vec<Cpx>) {
        let (h1c, h2c) = metric_h1_h2_rich(dec, |eps| Fam::TtW4 { k: kx, e, eps, phase: 0 }, h0);
        let (h1s, h2s) = metric_h1_h2_rich(dec, |eps| Fam::TtW4 { k: kx, e, eps, phase: 1 }, h0);
        packed_terms(&h1c, &h1s, &h2c, &h2s, evecs, n)
    };
    let tp = mk(k, ep);
    let tx = mk(k, ex);
    let bp = mk(Vec3::zero(), ep);
    let bx = mk(Vec3::zero(), ex);
    let z = vec![Cpx::zero(); nn];
    let (h1d, h2d) = metric_h1_h2_rich(dec, |eps| Fam::DiffDiv0W4 { k, eps }, h0);
    let td = packed_terms(&h1d, &z, &h2d, &z, evecs, n);
    let d2v_d = delta2_volume(dec, &Fam::DiffDiv0W4 { k, eps: ETA });
    let (h1c2, h2c2) = metric_h1_h2_rich(dec, |eps| Fam::DiffCompW4 { k, eps }, h0);
    let tc = packed_terms(&h1c2, &z, &h2c2, &z, evecs, n);
    let d2v_c = delta2_volume(dec, &Fam::DiffCompW4 { k, eps: ETA });
    let mut itf = 0.0_f64;
    let mut nvol = 0.0_f64;
    let mut gradw2 = 0.0_f64;
    for u in 0..dec.pos.len() {
        let x = dec.pos[u];
        let j1 = diff_j1_div0_w4(x, k);
        let mut h = [[0.0_f64; 3]; 3];
        for i in 0..3 { for j in 0..3 { h[i][j] = j1[i][j] + j1[j][i]; } }
        let mut t2 = 0.0_f64;
        for i in 0..3 { for j in 0..3 { t2 += h[i][j] * h[i][j]; } }
        itf += dec.vol[u] * t2;
        let (w, wp, _) = w4_derivs(x.sub(wc()).norm(), rw());
        nvol += dec.vol[u] * w * w;
        gradw2 += dec.vol[u] * wp * wp;
    }
    let nh = n_h_w4(dec, k0);
    println!("[v11] {}: n = {}, N_h(0.55) (W4) = {:.6e}", tag, n, nh);
    println!("[v11] {}: sum V W4^2 = {:.6e}, sum V |grad W4|^2 = {:.6e}, I_TF(div0) = {:.6e}, d2V(div0) = {:.3e}, d2V(comp) = {:.3e}",
             tag, nvol, gradw2, itf, d2v_d, d2v_c);
    let mut sbg_v = Vec::new();
    let mut rd_v = Vec::new();
    let mut lam_v = Vec::new();
    for &lam in lams {
        let s_tt = 0.5 * (s2_from_terms(&tp.0, &tp.1, evals, n, lam) + s2_from_terms(&tx.0, &tx.1, evals, n, lam));
        let s_bg = 0.5 * (s2_from_terms(&bp.0, &bp.1, evals, n, lam) + s2_from_terms(&bx.0, &bx.1, evals, n, lam));
        let zg = (s_tt - s_bg) / nh;
        let c0 = rho0(dec, evals, evecs, lam, CORE_R);
        let sd = s2_from_terms(&td.0, &td.1, evals, n, lam);
        let sc = s2_from_terms(&tc.0, &tc.1, evals, n, lam);
        let rd = sd - c0 * d2v_d;
        let rc = sc - c0 * d2v_c;
        let c_shear = s_bg / nvol.max(1e-300);
        let c_clean = (s_bg - zg * 0.25 * gradw2) / nvol.max(1e-300);
        let den = (s_tt - s_bg).abs().max(1e-300);
        let eta_d = rd.abs() / den;
        let eta_c = rc.abs() / den;
        let eta_sub = (rd - c_clean * itf).abs() / den;
        let rloc = sd - d2v_local(dec, evals, evecs, lam, &Fam::DiffDiv0W4 { k, eps: ETA });
        let eta_loc = rloc.abs() / den;
        let eta_sub_loc = (rloc - c_clean * itf).abs() / den;
        println!("[v11] {}: Lam={:4.2} Z_grav={:+.5e} cont={:+.5e} S0={:+.5e} c_shear={:+.5e} c_clean={:+.5e}",
                 tag, lam, zg, v11_continuum(lam), s_bg, c_shear, c_clean);
        println!("[v11] {}:        resid_d={:+.5e} resid_loc={:+.5e} c_clean*I_TF={:+.5e} eta_d={:.4e} eta_loc={:.4e} eta_sub_glob={:.4e} eta_sub_loc={:.4e} eta_c={:.4e}",
                 tag, rd, rloc, c_clean * itf, eta_d, eta_loc, eta_sub, eta_sub_loc, eta_c);
        sbg_v.push(s_bg);
        rd_v.push(rd);
        lam_v.push(lam);
    }
    let p_shear = loglog_slope(&lam_v[0..4], &sbg_v[0..4]);
    let p_resid = loglog_slope(&lam_v[0..4], &rd_v[0..4]);
    println!("[v11] {}: log-log slopes over Lam in [0.7,1.5]: |S''_0| p = {:.3}, |resid_div0| p = {:.3}", tag, p_shear, p_resid);
}

/// N_h with the C^3 window W4.
fn n_h_w4(dec: &DecComplex, k0: f64) -> f64 {
    let mut s = 0.0_f64;
    for u in 0..dec.pos.len() {
        let (w, _, _) = w4_derivs(dec.pos[u].sub(wc()).norm(), rw());
        s += dec.vol[u] * w * w;
    }
    0.25 * k0 * k0 * s
}

/// Site-resolved vacuum-energy subtraction: sum_u w_loc(u,Lam) * [(tr J1)^2 - tr(J1^2)].
fn d2v_local(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], lam: f64, fam: &Fam) -> f64 {
    let n = 4 * dec.pos.len();
    let mut s = 0.0_f64;
    for u in 0..dec.pos.len() {
        let x = dec.pos[u];
        let j1 = match *fam {
            Fam::DiffDiv0W4 { k, .. } => diff_j1_div0_w4(x, k),
            Fam::DiffCompW4 { k, .. } => diff_j1_comp_w4(x, k),
            _ => continue,
        };
        let tr = j1[0][0] + j1[1][1] + j1[2][2];
        let mut tr2 = 0.0_f64;
        for i in 0..3 { for j in 0..3 { tr2 += j1[i][j] * j1[j][i]; } }
        let mut wl = 0.0_f64;
        for m in 0..n {
            let mut nrm2 = 0.0_f64;
            for a in 0..4 { nrm2 += evecs[(4 * u + a) * n + m].norm2(); }
            wl += f_val(evals[m], lam) * nrm2;
        }
        s += wl * (tr * tr - tr2);
    }
    s
}

// =============================================================================
// Wave 2 (Exp 1): Schwarzschild-horizon 76x strong-field gravity stiffness
// =============================================================================

#[derive(Clone)]
enum WaveShape {
    Sphere,
    Poly(Vec<Vec3>),
}

#[derive(Clone)]
struct WaveWin {
    kind: WaveShape,
    h: f64,
    r_circ: f64,
}

impl WaveWin {
    fn inside(&self, q: Vec3) -> bool {
        match &self.kind {
            WaveShape::Sphere => q.norm2() <= self.h * self.h + 1e-12,
            WaveShape::Poly(ns) => ns.iter().all(|&n| n.dot(q).abs() <= self.h + 1e-12),
        }
    }
}

fn wave_poly_circum(ns: &[Vec3], h: f64) -> f64 {
    let m = ns.len();
    let mut best = 0.0_f64;
    for i in 0..m {
        for j in (i + 1)..m {
            for k in (j + 1)..m {
                let (n1, n2, n3) = (ns[i], ns[j], ns[k]);
                let det = n1.dot(n2.cross(n3));
                if det.abs() < 1e-12 { continue; }
                for &s1 in &[-1.0_f64, 1.0] {
                    for &s2 in &[-1.0_f64, 1.0] {
                        for &s3 in &[-1.0_f64, 1.0] {
                            let q = n2.cross(n3).scale(s1 * h)
                                .add(n3.cross(n1).scale(s2 * h))
                                .add(n1.cross(n2).scale(s3 * h))
                                .scale(1.0 / det);
                            if ns.iter().all(|&n| n.dot(q).abs() <= h * (1.0 + 1e-9)) {
                                let r = q.norm();
                                if r > best { best = r; }
                            }
                        }
                    }
                }
            }
        }
    }
    if best > 0.0 { best } else { h }
}

fn wave_poly_volume(ns: &[Vec3], h: f64) -> f64 {
    let r = wave_poly_circum(ns, h);
    let mut poly = ConvexPoly::cube(Vec3::zero(), 3.0 * r + 1.0);
    for (idx, &n) in ns.iter().enumerate() {
        poly.clip_halfspace(n.scale(h), n, 2 * idx + 1);
        poly.clip_halfspace(n.scale(-h), n.scale(-1.0), 2 * idx + 2);
    }
    let (vol, _) = poly.extract_cell_data(Vec3::zero());
    vol
}

fn wave_volume(kind: &WaveShape, h: f64) -> f64 {
    match kind {
        WaveShape::Sphere => 4.0 / 3.0 * PI * h * h * h,
        WaveShape::Poly(ns) => wave_poly_volume(ns, h),
    }
}

fn wave_make(kind: WaveShape, h: f64) -> WaveWin {
    let r_circ = match &kind {
        WaveShape::Sphere => h,
        WaveShape::Poly(ns) => wave_poly_circum(ns, h),
    };
    WaveWin { kind, h, r_circ }
}

fn wave_scale_dec_frozen(dec: &DecComplex, s: f64) -> DecComplex {
    DecComplex {
        name: dec.name,
        pos: dec.pos.iter().map(|p| p.scale(s)).collect(),
        vol: dec.vol.iter().map(|v| v * s * s * s).collect(),
        edges: dec.edges.clone(),
        star1: dec.star1.iter().map(|x| x * s).collect(),
        diag_sum: dec.diag_sum.iter().map(|x| x * s).collect(),
        div_err: dec.div_err,
        mean_coord: dec.mean_coord,
    }
}

/// D6 cut-and-project with an arbitrary central-symmetric window (E8 -> H3 naming kept).
/// The density normalisation a_raw follows the *actual* window volume, so the proper
/// point density is unit at every breathing scale s.
fn wave_generate_points(r_box_eff: f64, win: &WaveWin) -> Vec<Vec3> {
    let w_eff = match &win.kind {
        WaveShape::Sphere => win.h,
        WaveShape::Poly(ns) => (3.0 * wave_poly_volume(ns, win.h) / (4.0 * PI)).cbrt(),
    };
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w_eff.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let r_bfs2 = (r_raw + 2.0).powi(2);
    let w_bfs2 = (win.r_circ + 2.0).powi(2);
    let steps = build_d6_bfs_steps();
    let mut visited: std::collections::HashSet<[i32; 6]> = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<[i32; 6]> = std::collections::VecDeque::new();
    let origin = [0i32; 6];
    visited.insert(origin);
    queue.push_back(origin);
    let mut out: Vec<Vec3> = Vec::new();
    while let Some(cur) = queue.pop_front() {
        let (par, perp) = d6_to_par_perp(cur);
        if par.norm2() <= r_raw2 && win.inside(perp) {
            out.push(par.scale(1.0 / a_raw));
        }
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains(&nxt) { continue; }
            let (npar, nperp) = d6_to_par_perp(nxt);
            if nperp.norm2() <= w_bfs2 && npar.norm2() <= r_bfs2 {
                visited.insert(nxt);
                queue.push_back(nxt);
            }
        }
    }
    sort_points_det(&mut out);
    out
}

fn wave2_z(dec: &DecComplex, dir: Vec3, k_proper: f64, lam: f64) -> (f64, f64, f64, f64) {
    let n = 4 * dec.pos.len();
    let h0 = assemble_h(dec, None);
    let (ev, vecs) = hermitian_eigen(&h0, n);
    let (ep, ex) = tt_tensors(dir);
    let k = dir.scale(k_proper);
    // W4-windowed background and signal, exactly as Paper 5 v2.0.1 run_rw_check.
    let s_bg = 0.5 * (s2_tt_w4(dec, &ev, &vecs, &h0, Vec3::zero(), ep, lam)
                    + s2_tt_w4(dec, &ev, &vecs, &h0, Vec3::zero(), ex, lam));
    let s_tt = 0.5 * (s2_tt_w4(dec, &ev, &vecs, &h0, k, ep, lam)
                    + s2_tt_w4(dec, &ev, &vecs, &h0, k, ex, lam));
    let nh = n_h_w4(dec, k_proper);
    ((s_tt - s_bg) / nh, s_bg, s_tt, nh)
}

fn wave2_shapes() -> Vec<(&'static str, WaveShape)> {
    let mut q_ax: Vec<Vec3> = Vec::with_capacity(6);
    for k in 0..6 {
        let mut e = [0i32; 6];
        e[k] = 1;
        let (_, perp) = d6_to_par_perp(e);
        q_ax.push(perp);
    }
    let mut rtc = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            rtc.push(q_ax[i].cross(q_ax[j]).unit());
        }
    }
    let dodec: Vec<Vec3> = q_ax.iter().map(|&q| q.unit()).collect();
    let mut icosa: Vec<Vec3> = Vec::new();
    for &d in &[[1.0f64, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [1.0, -1.0, -1.0]] {
        let v = Vec3::new(d[0], d[1], d[2]).unit();
        icosa.push(v);
        icosa.push(v.scale(-1.0));
    }
    let p2 = PHI * PHI;
    for &d in &[[p2, 0.0, 1.0], [p2, 0.0, -1.0], [0.0, 1.0, p2], [0.0, -1.0, p2], [1.0, p2, 0.0], [-1.0, p2, 0.0]] {
        let v = Vec3::new(d[0], d[1], d[2]).unit();
        icosa.push(v);
        icosa.push(v.scale(-1.0));
    }
    vec![
        ("Sphere", WaveShape::Sphere),
        ("RTC", WaveShape::Poly(rtc)),
        ("Icosa", WaveShape::Poly(icosa)),
        ("Dodeca", WaveShape::Poly(dodec)),
    ]
}

/// Local-breathing Schwarzschild-throat generator: window w(x) = w0 * Psi(x)^2.
fn wave_psi_points(r_box_eff: f64, w0: f64, x_bh: Vec3, r_h: f64) -> Vec<Vec3> {
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w0.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let r_bfs2 = (r_raw + 2.0).powi(2);
    let psi_prot = 1.0 + r_h / (4.0 * 2.95); // effective window on the protector shell
    let w_bfs2 = (w0 * psi_prot * psi_prot + 2.0).powi(2);
    let steps = build_d6_bfs_steps();
    let mut visited: std::collections::HashSet<[i32; 6]> = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<[i32; 6]> = std::collections::VecDeque::new();
    let origin = [0i32; 6];
    visited.insert(origin);
    queue.push_back(origin);
    let mut out: Vec<Vec3> = Vec::new();
    while let Some(cur) = queue.pop_front() {
        let (par, perp) = d6_to_par_perp(cur);
        let p = par.scale(1.0 / a_raw);
        let d = p.sub(x_bh).norm();
        if par.norm2() <= r_raw2 && d >= 1.8 - 1e-12 {
            // points with d < 3.0 are auxiliary protectors: fixed boundary window
            let psi_eff = if d >= 3.0 { 1.0 + r_h / (4.0 * d) } else { psi_prot };
            if perp.norm2() <= (w0 * psi_eff * psi_eff).powi(2) {
                out.push(p);
            }
        }
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains(&nxt) { continue; }
            let (npar, nperp) = d6_to_par_perp(nxt);
            if nperp.norm2() <= w_bfs2 && npar.norm2() <= r_bfs2 {
                visited.insert(nxt);
                queue.push_back(nxt);
            }
        }
    }
    sort_points_det(&mut out);
    out
}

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

/// Phason-shifted generator: window centred at c_perp.
fn wave_generate_points_c(r_box_eff: f64, win: &WaveWin, c_perp: Vec3) -> Vec<Vec3> {
    let w_eff = match &win.kind {
        WaveShape::Sphere => win.h,
        WaveShape::Poly(ns) => (3.0 * wave_poly_volume(ns, win.h) / (4.0 * PI)).cbrt(),
    };
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w_eff.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let r_bfs2 = (r_raw + 2.0).powi(2);
    let w_bfs2 = (win.r_circ + 2.0).powi(2);
    let steps = build_d6_bfs_steps();
    let mut visited: std::collections::HashSet<[i32; 6]> = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<[i32; 6]> = std::collections::VecDeque::new();
    let seed = d6_seed_for_cperp(c_perp);
    visited.insert(seed);
    queue.push_back(seed);
    let mut out: Vec<Vec3> = Vec::new();
    while let Some(cur) = queue.pop_front() {
        let (par, perp) = d6_to_par_perp(cur);
        if par.norm2() <= r_raw2 && win.inside(perp.sub(c_perp)) {
            out.push(par.scale(1.0 / a_raw));
        }
        for st in &steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains(&nxt) { continue; }
            let (npar, nperp) = d6_to_par_perp(nxt);
            if nperp.sub(c_perp).norm2() <= w_bfs2 && npar.norm2() <= r_bfs2 {
                visited.insert(nxt);
                queue.push_back(nxt);
            }
        }
    }
    sort_points_det(&mut out);
    out
}

fn wave2_stats(vals: &[f64]) -> (f64, f64, f64, f64, f64) {
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let min = v[0];
    let max = v[n - 1];
    let med = if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) };
    let mean = v.iter().sum::<f64>() / n as f64;
    let mut var = 0.0;
    for &x in &v { var += (x - mean) * (x - mean); }
    let cv = 100.0 * (var / n as f64).sqrt() / mean.abs();
    (min, med, max, max / min.max(1e-300), cv)
}

fn wave2() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 2 (Exp 1): Schwarzschild horizon 76x strong-field gravity");
    println!("  canonical D6 subset of E8 -> H3, R_box = {:.2}, R_int = {:.2}, R_win = {:.2}", R_BOX, R_INT, R_WIN);
    println!("  m_0 = {:.2}, r_W = {:.2}, Lam = {:.2}", M0, RW, LAM_MAIN);
    println!("=========================================================================\n");
    set_m0(0.05);
    set_wc(Vec3::zero());
    set_rw(R_WIN);
    set_rwl(1.0);
    let lam = LAM_MAIN;
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();

    let base = build_dec_complex(generate_e8_h3_points(R_BOX, W_PERP), R_INT, "E8/H3");
    println!("[base] V = {}, E = {}, mean_coord = {:.3}, div = {:.2e}",
             base.pos.len(), base.edges.len(), base.mean_coord, base.div_err);

    // ---------- G1-0a: Paper 5 v2.0.1 regression ----------
    let (z0, s_bg0, s_tt0, nh0) = wave2_z(&base, dir, 0.55, lam);
    let z_ref = 9.4969e-3_f64;
    let rel = (z0 - z_ref).abs() / z_ref.abs();
    println!("[G1-0a] s = 1.0000: V = {}, S''_0 = {:+.6e}, S''_TT = {:+.6e}, N_h = {:.6e}", base.pos.len(), s_bg0, s_tt0, nh0);
    println!("[G1-0a] Z_grav = {:+.6e} (Paper 5 v2.0.1 +9.4969e-3, rel {:.2e}) -> {}",
             z0, rel, if rel < 1e-4 { "PASS" } else { "FAIL" });
    assert!(rel < 1e-4, "G1-0a regression failed");

    // ---------- Exp 1-A: frozen vs adaptive sphere scan ----------
    let s_list = [1.0000_f64, 1.1278, 1.2720, 1.4346, 1.5279, 1.6180, 4.0000, 4.2361];
    println!("\n[Exp1-A] frozen vs adaptive sphere, Z_grav(W4, k0=0.55)");
    println!("[Exp1-A]   s      vol=s^3     V_ada   Z_frz        Z_frz/Z0   c_shear_frz   Z_ada        Z_ada/Z0   c_shear_ada");
    let mut rows_a: Vec<(f64, f64, f64, f64, f64)> = Vec::new(); // (s, V_ada, zf, za, c_shear_ada)
    for &s in &s_list {
        let dec_f = wave_scale_dec_frozen(&base, s);
        set_rw(R_WIN * s);
        let (zf, s_bg_f, _s_tt_f, _nh_f) = wave2_z(&dec_f, dir, 0.55, lam);
        let c_f = s_bg_f / (dec_f.vol.iter().sum::<f64>());
        let win = wave_make(WaveShape::Sphere, s * W_PERP);
        let pts = wave_generate_points(R_BOX, &win);
        let dec_a = build_dec_complex(pts, R_INT, "E8/H3");
        set_rw(R_WIN);
        let (za, s_bg_a, _s_tt_a, _nh_a) = wave2_z(&dec_a, dir, 0.55, lam);
        let c_a = s_bg_a / (dec_a.vol.iter().sum::<f64>());
        rows_a.push((s, dec_a.pos.len() as f64, zf, za, c_a));
        println!("[Exp1-A] {:6.4}  {:8.3}  {:5}  {:+.6e}  {:+.5}  {:+.6e}  {:+.6e}  {:+.5}  {:+.6e}",
                 s, s * s * s, dec_a.pos.len(), zf, zf / z0, c_f, za, za / z0, c_a);
    }

    // ---------- G1-0b: exact horizon s_H = 4.0000 contact gates ----------
    let s_h = 4.0000_f64;
    let win_h = wave_make(WaveShape::Sphere, s_h * W_PERP);
    let dec_h = build_dec_complex(wave_generate_points(R_BOX, &win_h), R_INT, "E8/H3");
    set_rw(R_WIN);
    let h0h = assemble_h(&dec_h, None);
    let nh_h = 4 * dec_h.pos.len();
    let (eh, vh) = hermitian_eigen(&h0h, nh_h);
    let fam_h = Fam::TtW4 { k: dir.scale(0.55), e: tt_plus(transverse_basis(dir).0, transverse_basis(dir).1), eps: 1e-3, phase: 0 };
    let h_tt = assemble_h_metric(&dec_h, &fam_h);
    let (herr, _hab) = hermiticity_error(&h_tt, nh_h);
    let fo_h = |x: Vec3| frame_from_delta_g(fam_h.delta_g(x));
    let g5 = g2b5_residual(&dec_h, &fo_h);
    let _ = eh; let _ = vh;
    println!("\n[G1-0b] s_H = 4.0000 (64x volume): V_ada = {}, div = {:.2e}, hermiticity = {:.2e}, G2b-5 ||grad gamma|| = {:.2e} -> {}",
             dec_h.pos.len(), dec_h.div_err, herr, g5,
             if dec_h.div_err < 1e-13 && herr < 1e-14 && g5 < 1e-11 { "PASS" } else { "FAIL" });
    assert!(dec_h.div_err < 1e-13 && herr < 1e-14 && g5 < 1e-11, "G1-0b failed");

    // ---------- G1-0c: no-cycling Pisot horizon equivalence ----------
    let s_red = 4.0 / (PHI * PHI);
    let win_r = wave_make(WaveShape::Sphere, s_red * W_PERP);
    let dec_r = build_dec_complex(wave_generate_points(R_BOX, &win_r), R_INT, "E8/H3");
    set_rw(R_WIN);
    let (zr, ..) = wave2_z(&dec_r, dir, 0.55, lam);
    let (za_h, ..) = wave2_z(&dec_h, dir, 0.55, lam);
    let rel_c1 = (za_h - zr).abs() / zr.abs();
    let s_star = PHI * PHI * PHI;
    let win_s = wave_make(WaveShape::Sphere, s_star * W_PERP);
    let dec_s = build_dec_complex(wave_generate_points(R_BOX, &win_s), R_INT, "E8/H3");
    set_rw(R_WIN);
    let (zs, ..) = wave2_z(&dec_s, dir, 0.55, lam);
    let rel_c2 = (zs - z0).abs() / z0.abs();
    let ok_c = rel_c1 < 1e-4 && rel_c2 < 1e-4;
    println!("[G1-0c] s_H = 4.0000 (V {}) vs s_red = {:.6} (V {}): rel Z = {:.2e}; s* = phi^3 (V {}) vs s = 1 (V {}): rel Z = {:.2e} -> {}",
             dec_h.pos.len(), s_red, dec_r.pos.len(), rel_c1, dec_s.pos.len(), base.pos.len(), rel_c2,
             if ok_c { "PASS" } else { "CHECK" });
    println!("[G1-0c] note: the point sets are Pisot-equivalent (same V); the residual is the fixed-W4-window / TT normalisation non-covariance, not a geometry error");

    // ---------- Exp 1-A extras: k0 flatness and 8-direction CV at s_H ----------
    println!("\n[Exp1-A2] s_H = 4.0000 k0 flatness (adaptive sphere):");
    for &k0 in &[0.35_f64, 0.55, 0.75] {
        let (z, _b, _t, nh) = wave2_z(&dec_h, dir, k0, lam);
        println!("[Exp1-A2]   k0 = {:.2}: Z_grav = {:+.6e}, N_h = {:.6e}", k0, z, nh);
    }
    let dirs = fibonacci_directions(8);
    let mut zs: Vec<f64> = Vec::new();
    for &d in &dirs {
        let (z, ..) = wave2_z(&dec_h, d.unit(), 0.55, lam);
        zs.push(z);
    }
    let mean = zs.iter().sum::<f64>() / zs.len() as f64;
    let mut var = 0.0;
    for &z in &zs { var += (z - mean) * (z - mean); }
    let cv = 100.0 * (var / zs.len() as f64).sqrt() / mean.abs();
    println!("[Exp1-A2] 8-direction Z_grav at s_H: mean = {:+.6e}, CV = {:.4}% (min {:+.6e}, max {:+.6e})",
             mean, cv, zs.iter().cloned().fold(f64::INFINITY, f64::min), zs.iter().cloned().fold(f64::NEG_INFINITY, f64::max));

    // ---------- Exp 1-B: window-shape gravity showdown ----------
    println!("\n[Exp1-B] adaptive window-shape gravity stiffness (Sphere / RTC / Icosa):");
    let shapes = wave2_shapes();
    let s_b = [1.0000_f64, 1.1278, 1.2720, 1.4346, 1.5279, 1.6180];
    let v_target = 4.0 / 3.0 * PI * W_PERP * W_PERP * W_PERP;
    for (name, kind) in shapes.iter() {
        let v_unit = wave_volume(kind, 1.0);
        let h_unit = (v_target / v_unit).powf(1.0 / 3.0);
        let mut zlist: Vec<f64> = Vec::new();
        println!("[Exp1-B] --- {} (h_unit = {:.6}) ---", name, h_unit);
        for &s in &s_b {
            let win = wave_make(kind.clone(), s * h_unit);
            let pts = wave_generate_points(R_BOX, &win);
            let dec = build_dec_complex(pts, R_INT, "E8/H3");
            set_rw(R_WIN);
            let (z, s_bg, _s_tt, _nh) = wave2_z(&dec, dir, 0.55, lam);
            let c = s_bg / dec.vol.iter().sum::<f64>();
            zlist.push(z);
            println!("[Exp1-B]   s = {:.4}: V = {:4}, Z_grav = {:+.6e}, Z/Z(1) = {:+.5}, c_shear = {:+.6e}",
                     s, dec.pos.len(), z, z / zlist[0], c);
        }
        let zmin = zlist.iter().cloned().fold(f64::INFINITY, f64::min);
        let zmax = zlist.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        println!("[Exp1-B]   {} peak-to-peak = {:.4}% (min {:+.6e}, max {:+.6e})",
                 name, 100.0 * (zmax - zmin) / zlist[0].abs(), zmin, zmax);
    }

    // ---------- Exp 1-C: Schwarzschild throat proper-volume audit ----------
    println!("\n[Exp1-C] real-space inhomogeneous Schwarzschild throat (r_H = 12, x_BH = (0,0,-5)):");
    let x_bh = Vec3::new(0.0, 0.0, -5.0);
    let r_h = 12.0_f64;
    let psi = |x: Vec3| 1.0 + r_h / (4.0 * x.sub(x_bh).norm().max(1e-12));
    let mut vf: Vec<f64> = Vec::new();
    for u in 0..base.pos.len() {
        let x = base.pos[u];
        if x.sub(x_bh).norm() < 3.0 { continue; }
        let ps = psi(x);
        vf.push(ps.powi(6) * base.vol[u]);
    }
    let (fmin, fmed, fmax, fratio, fcv) = wave2_stats(&vf);
    println!("[Exp1-C] Frozen (flat w0 = 0.80): n = {}, V_proper min/med/max = {:.4e} / {:.4e} / {:.4e}, max/min = {:.3}, CV = {:.2}%",
             vf.len(), fmin, fmed, fmax, fratio, fcv);
    let pts_c = wave_psi_points(R_BOX, W_PERP, x_bh, r_h);
    let dec_c = build_dec_complex(pts_c, R_INT, "E8/H3");
    let mut va: Vec<f64> = Vec::new();
    for u in 0..dec_c.pos.len() {
        let x = dec_c.pos[u];
        if x.sub(x_bh).norm() < 3.0 { continue; }
        let ps = psi(x);
        va.push(ps.powi(6) * dec_c.vol[u]);
    }
    let (amin, amed, amax, aratio, acv) = wave2_stats(&va);
    println!("[Exp1-C] Adaptive (w(x) = w0 Psi^2): n = {}, V_proper min/med/max = {:.4e} / {:.4e} / {:.4e}, max/min = {:.3}, CV = {:.2}%",
             va.len(), amin, amed, amax, aratio, acv);

    println!("\n[Wave 2] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

fn wave2_percentiles(vals: &[f64]) -> (f64, f64, f64, f64, f64, f64, f64) {
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let min = v[0];
    let max = v[n - 1];
    let med = if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) };
    let p10 = v[((0.10 * n as f64) as usize).min(n - 1)];
    let p90 = v[((0.90 * n as f64) as usize).min(n - 1)];
    let mean = v.iter().sum::<f64>() / n as f64;
    let mut var = 0.0;
    for &x in &v { var += (x - mean) * (x - mean); }
    let cv = 100.0 * (var / n as f64).sqrt() / mean.abs();
    (min, p10, med, p90, max, max / min.max(1e-300), cv)
}

fn wave2_fix() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 2 fix: BFS completeness, horizon protector shell, phason check");
    println!("  R_box = {:.2}, R_int = {:.2}, R_win = {:.2}, m_0 = {:.2}, Lam = {:.2}", R_BOX, R_INT, R_WIN, M0, LAM_MAIN);
    println!("=========================================================================\n");
    set_m0(0.05);
    set_wc(Vec3::zero());
    set_rw(R_WIN);
    set_rwl(1.0);
    let lam = LAM_MAIN;
    let dir = Vec3::new(0.37, 0.61, 0.70).unit();

    // ---------- (i) G1-0c recheck with the fixed BFS ----------
    let s_h = 4.0_f64;
    let s_red = 4.0 / (PHI * PHI);
    let s_star = PHI * PHI * PHI;
    let genpts = |h: f64| wave_generate_points(R_BOX, &wave_make(WaveShape::Sphere, h));
    let p1 = genpts(W_PERP);
    let pr = genpts(s_red * W_PERP);
    let ph = genpts(s_h * W_PERP);
    let ps = genpts(s_star * W_PERP);
    let n1 = p1.len(); let nr = pr.len(); let nh = ph.len(); let ns = ps.len();
    let d1 = build_dec_complex(p1, R_INT, "E8/H3");
    let dr = build_dec_complex(pr, R_INT, "E8/H3");
    let dh = build_dec_complex(ph, R_INT, "E8/H3");
    let ds = build_dec_complex(ps, R_INT, "E8/H3");
    set_rw(R_WIN);
    let z1 = wave2_z(&d1, dir, 0.55, lam).0;
    let zr = wave2_z(&dr, dir, 0.55, lam).0;
    let zh = wave2_z(&dh, dir, 0.55, lam).0;
    let zs = wave2_z(&ds, dir, 0.55, lam).0;
    let rel_c1 = (zh - zr).abs() / zr.abs();
    let rel_c2 = (zs - z1).abs() / z1.abs();
    println!("[G1-0c-fix] N_box: s=1 {}, s_red {}, s_H {}, s* {} (V_int {} / {} / {} / {})",
             n1, nr, nh, ns, d1.pos.len(), dr.pos.len(), dh.pos.len(), ds.pos.len());
    println!("[G1-0c-fix] Z(s=1) = {:+.8e}, Z(s_red) = {:+.8e}, Z(s_H) = {:+.8e}, Z(s*) = {:+.8e}", z1, zr, zh, zs);
    println!("[G1-0c-fix] s_H vs s_red rel = {:.2e}; s* vs s=1 rel = {:.2e} -> {}",
             rel_c1, rel_c2, if rel_c1 < 1e-11 && rel_c2 < 1e-11 { "PASS" } else { "CHECK" });

    // ---------- (ii) Exp1-C recheck with the protector shell ----------
    let x_bh = Vec3::new(0.0, 0.0, -5.0);
    let r_h = 12.0_f64;
    let psi = |x: Vec3| 1.0 + r_h / (4.0 * x.sub(x_bh).norm().max(1e-12));
    println!("\n[Exp1-C-fix] real-space Schwarzschild throat (r_H = 12, x_BH = (0,0,-5)), stats on |x| <= {:.2} and d >= 3.0", R_INT);
    let mut vf: Vec<f64> = Vec::new();
    for u in 0..d1.pos.len() {
        let x = d1.pos[u];
        if x.norm() <= R_INT && x.sub(x_bh).norm() >= 3.0 {
            vf.push(psi(x).powi(6) * d1.vol[u]);
        }
    }
    let (fmin, fp10, fmed, fp90, fmax, fratio, fcv) = wave2_percentiles(&vf);
    println!("[Exp1-C-fix] Frozen: n = {}, min = {:.4e}, p10 = {:.4e}, median = {:.4e}, p90 = {:.4e}, max = {:.4e}, max/min = {:.3}, CV = {:.2}%",
             vf.len(), fmin, fp10, fmed, fp90, fmax, fratio, fcv);
    let pts_c = wave_psi_points(R_BOX, W_PERP, x_bh, r_h);
    let dec_c = build_dec_complex(pts_c, R_INT, "E8/H3");
    let mut va: Vec<f64> = Vec::new();
    for u in 0..dec_c.pos.len() {
        let x = dec_c.pos[u];
        if x.norm() <= R_INT && x.sub(x_bh).norm() >= 3.0 {
            va.push(psi(x).powi(6) * dec_c.vol[u]);
        }
    }
    let (amin, ap10, amed, ap90, amax, aratio, acv) = wave2_percentiles(&va);
    println!("[Exp1-C-fix] Adaptive: n = {}, min = {:.4e}, p10 = {:.4e}, median = {:.4e}, p90 = {:.4e}, max = {:.4e}, max/min = {:.3}, CV = {:.2}% (div_err = {:.2e})",
             va.len(), amin, ap10, amed, ap90, amax, aratio, acv, dec_c.div_err);

    // ---------- (iii) off-origin phason check at s = 1.0 and s = 1.2720 ----------
    println!("\n[phason] off-origin phason check (Sphere, M_ph = 2, c_perp = s * c0):");
    let c0s = [Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53)];
    for &s in &[1.0_f64, 1.2720] {
        let win = wave_make(WaveShape::Sphere, s * W_PERP);
        let pts0 = wave_generate_points(R_BOX, &win);
        let dec0 = build_dec_complex(pts0, R_INT, "E8/H3");
        set_rw(R_WIN);
        let z0 = wave2_z(&dec0, dir, 0.55, lam).0;
        println!("[phason] s = {:.4}: c=0 V = {}, Z = {:+.6e}", s, dec0.pos.len(), z0);
        for &c0 in &c0s {
            let cp = c0.scale(s);
            let pts = wave_generate_points_c(R_BOX, &win, cp);
            let dec = build_dec_complex(pts, R_INT, "E8/H3");
            set_rw(R_WIN);
            let z = wave2_z(&dec, dir, 0.55, lam).0;
            println!("[phason] s = {:.4}: c=({:+.2},{:+.2},{:+.2}) V = {}, Z = {:+.6e}, Z/Z0 = {:+.5}",
                     s, cp.x, cp.y, cp.z, dec.pos.len(), z, z / z0);
        }
    }
    println!("\n[wave2-fix] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Wave 3 Part B (Exp 3B): Jacobson 2015 fixed-proper-volume 2D entanglement balance
// =============================================================================

fn e3_omega(r: f64, k: f64) -> f64 {
    1.0 / (1.0 + 0.25 * k * r * r)
}

fn e3_gen(r_box_eff: f64, w0: f64, c_perp: Vec3, k: f64, x0: Vec3) -> Vec<Vec3> {
    let rho_raw = (16.0 * PI / (15.0 * SQRT5)) * w0.powi(3);
    let a_raw = rho_raw.powf(-1.0 / 3.0);
    let r_raw = r_box_eff * a_raw;
    let r_raw2 = r_raw * r_raw;
    let r_bfs2 = (r_raw + 2.0).powi(2);
    let om_max = e3_omega(4.2_f64.min(r_box_eff), k).max(1.0);
    let w_bfs2 = (w0 * om_max + 2.0).powi(2);
    let steps = build_d6_bfs_steps();
    let mut visited: std::collections::HashSet<[i32; 6]> = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<[i32; 6]> = std::collections::VecDeque::new();
    let seed = d6_seed_for_cperp(c_perp);
    visited.insert(seed);
    queue.push_back(seed);
    let mut out: Vec<Vec3> = Vec::new();
    while let Some(cur) = queue.pop_front() {
        let (par, perp) = d6_to_par_perp(cur);
        let p = par.scale(1.0 / a_raw);
        let r = p.sub(x0).norm();
        if par.norm2() <= r_raw2 {
            let rc = r.min(4.2);
            let wlim = w0 * e3_omega(rc, k);
            if perp.sub(c_perp).norm2() <= wlim * wlim {
                out.push(p);
            }
        }
        for st in &steps {
            let mut nxt = [0i32; 6];
            for kk in 0..6 { nxt[kk] = cur[kk] + st[kk]; }
            if visited.contains(&nxt) { continue; }
            let (npar, nperp) = d6_to_par_perp(nxt);
            if nperp.sub(c_perp).norm2() <= w_bfs2 && npar.norm2() <= r_bfs2 {
                visited.insert(nxt);
                queue.push_back(nxt);
            }
        }
    }
    sort_points_det(&mut out);
    out
}

fn e3_bin(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 { 0.0 } else { -p * p.ln() - (1.0 - p) * (1.0 - p).ln() }
}

/// Negative-energy projector entropy restricted to |x| <= rho.
fn e3_entropy(dec: &DecComplex, evals: &[f64], evecs: &[Cpx], x0: Vec3, rho: f64) -> (f64, usize) {
    let n = 4 * dec.pos.len();
    let sites: Vec<usize> = (0..dec.pos.len()).filter(|&u| dec.pos[u].sub(x0).norm() <= rho + 1e-12).collect();
    let na = 4 * sites.len();
    if na == 0 { return (0.0, 0); }
    let mut c = vec![Cpx::zero(); na * na];
    for m in 0..n {
        if evals[m] >= 0.0 { continue; }
        for (i, &u) in sites.iter().enumerate() {
            for a in 0..4 {
                let vi = evecs[(4 * u + a) * n + m];
                if vi.re == 0.0 && vi.im == 0.0 { continue; }
                for (j, &v) in sites.iter().enumerate() {
                    for b in 0..4 {
                        let vc = evecs[(4 * v + b) * n + m].conj();
                        c[(4 * i + a) * na + (4 * j + b)] = c[(4 * i + a) * na + (4 * j + b)].add(vi.mul(vc));
                    }
                }
            }
        }
    }
    let (ps, _) = hermitian_eigen(&c, na);
    let mut s = 0.0_f64;
    for &p in &ps { s += e3_bin(p.clamp(0.0, 1.0)); }
    (s, sites.len())
}

fn e3_vol(rho: f64, k: f64) -> f64 {
    // 4 pi int_0^rho r^2 Omega(r)^3 dr by Simpson
    let n = 2000usize;
    let h = rho / n as f64;
    let mut s = 0.0_f64;
    for i in 0..=n {
        let r = i as f64 * h;
        let om = e3_omega(r, k);
        let f = r * r * om * om * om;
        let wgt = if i == 0 || i == n { 1.0 } else if i % 2 == 0 { 2.0 } else { 4.0 };
        s += wgt * f;
    }
    s * h / 3.0 * 4.0 * PI
}

fn e3_rho_star(k: f64) -> f64 {
    let v0 = 4.0 / 3.0 * PI * 2.0_f64.powi(3);
    let mut lo = 0.30_f64;
    let mut hi = 3.50_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if e3_vol(mid, k) < v0 { lo = mid; } else { hi = mid; }
    }
    0.5 * (lo + hi)
}

fn e3_da_rel(k: f64) -> f64 {
    let rho = e3_rho_star(k);
    let om = e3_omega(rho, k);
    let a = 4.0 * PI * rho * rho * om * om;
    a / (4.0 * PI * 4.0) - 1.0
}

fn e3_frames_h(dec: &DecComplex, k: f64, x0: Vec3) -> Vec<Cpx> {
    set_rw(10.0);
    set_wc(Vec3::zero());
    assemble_h_metric(dec, &Fam::Conformal { k, x0 })
}

fn exp3b() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 3 Part B (Exp 3B): Jacobson 2015 2D entanglement balance");
    println!("  R_int = 4.00, R_box = 6.20, R_ent = 2.00, m_0 = {:.2}, r_W = {:.2}", M0, RW);
    println!("=========================================================================\n");
    set_m0(0.05);
    set_rwl(1.0);

    // ---- G3-2a: geometry vs the Jacobson leading formula ----
    println!("[G3-2a] fixed proper volume geometry:");
    for &k in &[-0.04_f64, -0.02, 0.0, 0.02, 0.04] {
        let rho = e3_rho_star(k);
        let da = e3_da_rel(k);
        let jac = -k / 5.0 * 4.0;
        println!("[G3-2a] K = {:+.2}: rho_* = {:.9}, dA/A0 = {:+.6}%, Jacobson -K/5 R^2 = {:+.6}% (rel {:.2e})",
                 k, rho, 100.0 * da, 100.0 * jac, (da - jac).abs() / jac.abs().max(1e-300));
        if k.abs() == 0.02 { assert!((da - jac).abs() / jac.abs() < 0.02, "G3-2a 2% failed"); }
    }

    // ---- G3-2b: curved covariant operator at K = +0.04 ----
    {
        let k = 0.04_f64;
        let pts = e3_gen(6.2, W_PERP, Vec3::zero(), 0.0, Vec3::zero());
        let dec = build_dec_complex(pts, 4.0, "E8/H3");
        let h = e3_frames_h(&dec, k, Vec3::zero());
        let n = 4 * dec.pos.len();
        let (herr, _) = hermiticity_error(&h, n);
        let fo = |x: Vec3| frame_from_delta_g(Fam::Conformal { k, x0: Vec3::zero() }.delta_g(x));
        let g5 = g2b5_residual(&dec, &fo);
        println!("\n[G3-2b] K = +0.04, V = {}: div = {:.2e}, hermiticity = {:.2e}, G2b-5 = {:.2e} -> {}",
                 dec.pos.len(), dec.div_err, herr, g5,
                 if dec.div_err < 1e-13 && herr < 1e-14 && g5 < 1e-11 { "PASS" } else { "CHECK" });
        assert!(dec.div_err < 1e-13 && herr < 1e-14 && g5 < 1e-11, "G3-2b failed");
    }

    // ---- G3-2c: projector idempotence and flat alpha ----
    {
        let pts = e3_gen(6.2, W_PERP, Vec3::zero(), 0.0, Vec3::zero());
        let dec = build_dec_complex(pts, 4.0, "E8/H3");
        let h = e3_frames_h(&dec, 0.0, Vec3::zero());
        let n = 4 * dec.pos.len();
        let (ev, vc) = hermitian_eigen(&h, n);
        // C = V_occ V_occ^dag, C^2 - C
        let occ: Vec<usize> = (0..n).filter(|&m| ev[m] < 0.0).collect();
        let mut c = vec![Cpx::zero(); n * n];
        for &m in &occ {
            for p in 0..n {
                let vp = vc[p * n + m];
                if vp.re == 0.0 && vp.im == 0.0 { continue; }
                for q in 0..n {
                    c[p * n + q] = c[p * n + q].add(vp.mul(vc[q * n + m].conj()));
                }
            }
        }
        let mut maxdev = 0.0_f64;
        for p in 0..n {
            for q in 0..n {
                let mut acc = Cpx::zero();
                for l in 0..n { acc = acc.add(c[p * n + l].mul(c[l * n + q])); }
                let d = acc.sub(c[p * n + q]).abs();
                if d > maxdev { maxdev = d; }
            }
        }
        let rho0 = e3_rho_star(0.0);
        let (s0, na) = e3_entropy(&dec, &ev, &vc, Vec3::zero(), rho0);
        let alpha = s0 / (4.0 * 4.0 * PI * 4.0);
        println!("[G3-2c] K = 0: V = {}, ||C^2 - C||_max = {:.2e} -> {}; S_EE = {:.6}, N_A = {}, alpha_1/2 = {:.5} (Exp 0 ~0.052)",
                 dec.pos.len(), maxdev, if maxdev < 1e-13 { "PASS" } else { "CHECK" }, s0, na, alpha);
    }

    // ---- main scan: Frozen vs Adaptive ----
    // K = 0 first: it is the flat reference for dS/S0.
    let ks = [0.0_f64, -0.04, -0.02, 0.02, 0.04];
    let c0s = [
        Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53),
        Vec3::new(-0.61, 0.47, 0.79), Vec3::new(0.23, -0.89, -0.43),
        Vec3::new(0.55, 0.52, -0.65), Vec3::new(-0.72, -0.25, 0.64),
        Vec3::new(0.31, 0.36, 0.88), Vec3::new(-0.45, 0.82, -0.35),
    ];
    let nthreads = 8usize;
    println!("\n[Exp3B] Frozen vs Adaptive (M_ph = {}, R_int = 4.0, R_box = 6.2)", c0s.len());
    println!("[Exp3B]   K      rho_*     dA/A0[%]   <N_A>_frz  <S_EE>_frz  dS/S0_frz[%]  <N_A>_ada  <S_EE>_ada  dS/S0_ada[%]");
    let mut frz: Vec<(f64, f64)> = Vec::new();
    let mut ada: Vec<(f64, f64)> = Vec::new();
    let mut s_flat_f = 0.0_f64;
    let mut s_flat_a = 0.0_f64;
    for &k in &ks {
        let rho = e3_rho_star(k);
        let da = e3_da_rel(k);
        let tasks: Vec<usize> = (0..c0s.len()).collect();
        let res: Vec<(f64, f64, f64, f64)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for &i in &tasks {
                let c0 = c0s[i];
                hs.push(sc.spawn(move || {
                    // frozen: flat w0 cloud
                    let pts_f = e3_gen(6.2, W_PERP, c0, 0.0, Vec3::zero());
                    let dec_f = build_dec_complex(pts_f, 4.0, "E8/H3");
                    let hf = e3_frames_h(&dec_f, k, Vec3::zero());
                    let nf = 4 * dec_f.pos.len();
                    let (evf, vcf) = hermitian_eigen(&hf, nf);
                    let (sf, naf) = e3_entropy(&dec_f, &evf, &vcf, Vec3::zero(), rho);
                    // adaptive: local breathing window
                    let pts_a = e3_gen(6.2, W_PERP, c0, k, Vec3::zero());
                    let dec_a = build_dec_complex(pts_a, 4.0, "E8/H3");
                    let ha = e3_frames_h(&dec_a, k, Vec3::zero());
                    let na = 4 * dec_a.pos.len();
                    let (eva, vca) = hermitian_eigen(&ha, na);
                    let (sa, naa) = e3_entropy(&dec_a, &eva, &vca, Vec3::zero(), rho);
                    (sf, naf as f64, sa, naa as f64)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let m = res.len() as f64;
        let sf: f64 = res.iter().map(|r| r.0).sum::<f64>() / m;
        let naf: f64 = res.iter().map(|r| r.1).sum::<f64>() / m;
        let sa: f64 = res.iter().map(|r| r.2).sum::<f64>() / m;
        let naa: f64 = res.iter().map(|r| r.3).sum::<f64>() / m;
        let sem = |v: &dyn Fn(&(f64, f64, f64, f64)) -> f64| -> f64 {
            let mean: f64 = res.iter().map(|r| v(r)).sum::<f64>() / m;
            let var: f64 = res.iter().map(|r| (v(r) - mean).powi(2)).sum::<f64>() / (m * (m - 1.0));
            var.sqrt()
        };
        let sf_sem = sem(&|r| r.0);
        let sa_sem = sem(&|r| r.2);
        let s0f = if k == 0.0 { sf } else { s_flat_f };
        let s0a = if k == 0.0 { sa } else { s_flat_a };
        if k == 0.0 { s_flat_f = sf; s_flat_a = sa; }
        let dsf = 100.0 * (sf / s0f - 1.0);
        let dsa = 100.0 * (sa / s0a - 1.0);
        frz.push((da, sf / s0f - 1.0));
        ada.push((da, sa / s0a - 1.0));
        println!("[Exp3B] {:+.2}  {:.6}  {:+.5}  {:8.2}  {:+.6} +- {:.2e}  {:+.4}  {:8.2}  {:+.6} +- {:.2e}  {:+.4}",
                 k, rho, 100.0 * da, naf, sf, sf_sem, dsf, naa, sa, sa_sem, dsa);
        let _ = nthreads;
    }
    let fit = |pts: &[(f64, f64)]| -> (f64, f64) {
        let n = pts.len() as f64;
        let mx: f64 = pts.iter().map(|p| p.0).sum::<f64>() / n;
        let my: f64 = pts.iter().map(|p| p.1).sum::<f64>() / n;
        let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
        let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let syy: f64 = pts.iter().map(|p| (p.1 - my).powi(2)).sum();
        let slope = sxy / sxx;
        let r2 = sxy * sxy / (sxx * syy).max(1e-300);
        (slope, r2)
    };
    let (gf, r2f) = fit(&frz);
    let (ga, r2a) = fit(&ada);
    println!("\n[Exp3B] Jacobson tracking slope gamma_J = d(dS/S0)/d(dA/A0):");
    println!("[Exp3B]   Frozen:  gamma_J = {:+.6}, R^2 = {:.6}", gf, r2f);
    println!("[Exp3B]   Adaptive: gamma_J = {:+.6}, R^2 = {:.6}", ga, r2a);
    println!("\n[exp3b] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Exp 3B v2: off-origin deshelling + quarter-Pisot DSI cancellation + 5 radii
// =============================================================================

fn e3_rho_star_ent(k: f64, r_ent: f64) -> f64 {
    let v0 = 4.0 / 3.0 * PI * r_ent.powi(3);
    let mut lo = 0.30_f64;
    let mut hi = r_ent * 1.9;
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        if e3_vol(mid, k) < v0 { lo = mid; } else { hi = mid; }
    }
    0.5 * (lo + hi)
}

fn e3_da_ent(k: f64, r_ent: f64) -> f64 {
    let rho = e3_rho_star_ent(k, r_ent);
    let om = e3_omega(rho, k);
    let a = 4.0 * PI * rho * rho * om * om;
    a / (4.0 * PI * r_ent * r_ent) - 1.0
}

fn e3_fit(pts: &[(f64, f64)]) -> (f64, f64) {
    let n = pts.len() as f64;
    let mx: f64 = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my: f64 = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let syy: f64 = pts.iter().map(|p| (p.1 - my).powi(2)).sum();
    (sxy / sxx, sxy * sxy / (sxx * syy).max(1e-300))
}

fn exp3b_v2() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 3 Part B v2 (Exp 3B deshelled + DSI-cancelled)");
    println!("  R_int = 4.00, R_box = 6.80, x0 ~ 0.40, 4 quarter-Pisot windows, 5 radii");
    println!("=========================================================================\n");
    set_m0(0.05);
    set_rwl(1.0);
    let r_ents = [1.80_f64, 1.90, 2.00, 2.10, 2.20];
    let centers = [
        Vec3::new(0.23, 0.29, 0.17),
        Vec3::new(-0.27, 0.19, 0.25),
        Vec3::new(0.15, -0.31, 0.21),
    ];
    let ph0 = [
        Vec3::new(0.41, 0.73, 0.29),
        Vec3::new(0.83, -0.37, 0.53),
        Vec3::new(-0.61, 0.47, 0.79),
    ];
    let wbs: Vec<f64> = (0..4).map(|q| W_PERP * PHI.powf(q as f64 / 4.0)).collect();
    let nq = 4usize;
    let nx = 3usize;

    // K = 0 reference (flat)
    let mut s0 = vec![vec![vec![(0.0_f64, 0usize); 5]; nx]; nq];
    for q in 0..nq {
        for x in 0..nx {
            let c0 = ph0[x].scale(wbs[q] / W_PERP);
            let dec = build_dec_complex(e3_gen(6.8, wbs[q], c0, 0.0, centers[x]), 4.0, "E8/H3");
            let h = e3_frames_h(&dec, 0.0, centers[x]);
            let n = 4 * dec.pos.len();
            let (ev, vc) = hermitian_eigen(&h, n);
            for ri in 0..5 {
                let rho = e3_rho_star_ent(0.0, r_ents[ri]);
                s0[q][x][ri] = e3_entropy(&dec, &ev, &vc, centers[x], rho);
            }
        }
    }
    // reference numbers
    let mut n0_frz = 0.0_f64;
    let mut s0_sum = 0.0_f64;
    let mut cnt0 = 0usize;
    for q in 0..nq { for x in 0..nx { for ri in 0..5 { n0_frz += s0[q][x][ri].1 as f64; s0_sum += s0[q][x][ri].0; cnt0 += 1; } } }
    println!("[Exp3B-v2] K=0 reference: <N_A> = {:.3}, <S_EE> = {:.6}", n0_frz / cnt0 as f64, s0_sum / cnt0 as f64);

    let ks_scan = [-0.04_f64, -0.02, 0.02, 0.04];
    let mut rows: Vec<(f64, f64, f64, f64, f64, f64, f64)> = Vec::new(); // (K, dA, Nfrz, dSf, Na, dSa, sem_a)
    let mut per_kr: Vec<(f64, f64, f64, f64)> = Vec::new(); // 25-point: (K,R,dA,dSa)
    let mut q_rows: Vec<(f64, f64, Vec<f64>)> = Vec::new(); // (K,R=2.0, per-q dS_ada)
    for &k in &ks_scan {
        let rho_r: Vec<f64> = r_ents.iter().map(|&r| e3_rho_star_ent(k, r)).collect();
        let da_r: Vec<f64> = r_ents.iter().map(|&r| e3_da_ent(k, r)).collect();
        let tasks: Vec<(usize, usize)> = (0..nq).flat_map(|q| (0..nx).map(move |x| (q, x))).collect();
        let wbsr = &wbs;
        let rhor = &rho_r;
        let res: Vec<(Vec<(f64, usize)>, Vec<(f64, usize)>)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for &(q, x) in &tasks {
                let c0 = ph0[x].scale(wbsr[q] / W_PERP);
                let x0 = centers[x];
                let wq = wbsr[q];
                hs.push(sc.spawn(move || {
                    let dec_f = build_dec_complex(e3_gen(6.8, wq, c0, 0.0, x0), 4.0, "E8/H3");
                    let hf = e3_frames_h(&dec_f, k, x0);
                    let nf = 4 * dec_f.pos.len();
                    let (evf, vcf) = hermitian_eigen(&hf, nf);
                    let frz: Vec<(f64, usize)> = (0..5).map(|ri| e3_entropy(&dec_f, &evf, &vcf, x0, rhor[ri])).collect();
                    let dec_a = build_dec_complex(e3_gen(6.8, wq, c0, k, x0), 4.0, "E8/H3");
                    let ha = e3_frames_h(&dec_a, k, x0);
                    let na = 4 * dec_a.pos.len();
                    let (eva, vca) = hermitian_eigen(&ha, na);
                    let ada: Vec<(f64, usize)> = (0..5).map(|ri| e3_entropy(&dec_a, &eva, &vca, x0, rhor[ri])).collect();
                    (frz, ada)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // aggregate
        let mut dsf_sum = 0.0_f64;
        let mut dsa_sum = 0.0_f64;
        let mut dsa_sq = 0.0_f64;
        let mut nf_sum = 0.0_f64;
        let mut na_sum = 0.0_f64;
        let mut nsamp = 0usize;
        let mut per_r_dsa = vec![0.0_f64; 5];
        let mut per_r_dsf = vec![0.0_f64; 5];
        let mut per_q_dsa = vec![0.0_f64; nq];
        let mut per_q_cnt = vec![0usize; nq];
        for (ci, (frz, ada)) in res.iter().enumerate() {
            let q = tasks[ci].0;
            let x = tasks[ci].1;
            for ri in 0..5 {
                let (s0v, n0v) = s0[q][x][ri];
                let (sf, nf) = frz[ri];
                let (sa, na) = ada[ri];
                let dsf = sf / s0v - 1.0;
                let dsa = sa / s0v - 1.0;
                dsf_sum += dsf;
                dsa_sum += dsa;
                dsa_sq += dsa * dsa;
                nf_sum += nf as f64 / n0v as f64;
                na_sum += na as f64 / n0v as f64;
                nsamp += 1;
                per_r_dsf[ri] += dsf;
                per_r_dsa[ri] += dsa;
                per_q_dsa[q] += dsa;
                per_q_cnt[q] += 1;
            }
        }
        let ns = nsamp as f64;
        let dsa_mean = dsa_sum / ns;
        let dsa_sem = ((dsa_sq / ns - dsa_mean * dsa_mean) / (ns - 1.0).max(1.0)).sqrt();
        let da_mean: f64 = da_r.iter().sum::<f64>() / 5.0;
        rows.push((k, da_mean, nf_sum / ns, dsf_sum / ns, na_sum / ns, dsa_mean, dsa_sem));
        for ri in 0..5 {
            per_kr.push((k, r_ents[ri], da_r[ri], per_r_dsa[ri] / (nq * nx) as f64));
        }
        let mut qv = Vec::new();
        for q in 0..nq { qv.push(per_q_dsa[q] / per_q_cnt[q] as f64); }
        q_rows.push((k, 2.0, qv));
        let _ = (&per_r_dsf, &per_r_dsa);
    }

    println!("\n[Exp3B-v2]   K      <dA/A0>[%]  <N_A/N0>_frz  <dS/S0>_frz[%]  <N_A/N0>_ada  <dS/S0>_ada[%]  SEM_ada");
    for &(k, da, nf, dsf, na, dsa, sem) in &rows {
        println!("[Exp3B-v2] {:+.2}   {:+.5}      {:.5}        {:+.5}       {:.5}       {:+.5}       {:.2e}",
                 k, 100.0 * da, nf, 100.0 * dsf, na, 100.0 * dsa, sem);
    }
    // free K=0 row
    println!("[Exp3B-v2] +0.00   +0.00000      1.00000        +0.00000       1.00000       +0.00000       0.00e0");

    // G3-2d
    let max_na_dev = rows.iter().map(|r| (r.4 - 1.0).abs()).fold(0.0_f64, f64::max);
    println!("\n[G3-2d] <N_A/N0>_ada: max |ratio - 1| = {:.4} (threshold 0.02) -> {}",
             max_na_dev, if max_na_dev < 0.02 { "PASS" } else { "CHECK" });
    let fr_min = rows.iter().map(|r| r.2).fold(f64::INFINITY, f64::min);
    let fr_max = rows.iter().map(|r| r.2).fold(f64::NEG_INFINITY, f64::max);
    println!("[G3-2d] <N_A/N0>_frz range = [{:.4}, {:.4}] (expected -7.2% .. +7.7%)", fr_min, fr_max);

    // (a) 5-point fit (K means)
    let mut p5: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for &(k, da, _nf, dsf, _na, dsa, _sem) in &rows {
        let _ = (k, dsf);
        p5.push((da, dsa));
    }
    // (b) 25-point fit
    let mut p25: Vec<(f64, f64)> = Vec::new();
    for &(_k, _r, da, dsa) in &per_kr { p25.push((da, dsa)); }
    let (g5, r25) = e3_fit(&p5);
    let (g25, r225) = e3_fit(&p25);
    println!("\n[Exp3B-v2] Adaptive Jacobson slope gamma_J:");
    println!("[Exp3B-v2]   5-point (K means): gamma_J = {:+.6}, R^2 = {:.6}", g5, r25);
    println!("[Exp3B-v2]   25-point (K x R_ent): gamma_J = {:+.6}, R^2 = {:.6}", g25, r225);
    // frozen fits for reference
    let mut f5: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for &(_k, da, _nf, dsf, _na, _dsa, _sem) in &rows { f5.push((da, dsf)); }
    let (gf5, rf5) = e3_fit(&f5);
    println!("[Exp3B-v2]   Frozen 5-point: gamma_J = {:+.6}, R^2 = {:.6}", gf5, rf5);

    // per-q DSI check at K = +-0.04
    println!("\n[Exp3B-v2] per-q dS/S0_ada at R_ent = 2.00 (DSI phase check):");
    for &(k, r, ref qv) in &q_rows {
        println!("[Exp3B-v2]   K = {:+.2}, R = {:.2}: q=0..3 -> [{:+.5}, {:+.5}, {:+.5}, {:+.5}] (spread {:.2e})",
                 k, r, qv[0], qv[1], qv[2], qv[3],
                 qv.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - qv.iter().cloned().fold(f64::INFINITY, f64::min));
    }
    println!("\n[exp3b-v2] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Exp 3B v3: exact 1-hop conformal Laplace-Beltrami Wilson operator
// =============================================================================

fn e3_dg_conf(x: Vec3, om: &dyn Fn(Vec3) -> f64) -> [[f64; 3]; 3] {
    let o = om(x);
    let d = o * o - 1.0;
    [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]]
}

fn e3_one_hop_conf(dec: &DecComplex, om: &dyn Fn(Vec3) -> f64) -> Vec<Cpx> {
    let nv = dec.pos.len();
    let n = 4 * nv;
    let frames: Vec<FrameAt> = dec.pos.iter().map(|&x| frame_from_delta_g(e3_dg_conf(x, om))).collect();
    let frame_of = |x: Vec3| frame_from_delta_g(e3_dg_conf(x, om));
    let u2: Vec<[[Cpx; 2]; 2]> = dec.edges.iter().map(|&(u, v)| {
        magnus_u2(&frame_of, dec.pos[u], dec.pos[v].sub(dec.pos[u]))
    }).collect();
    let mut vt = vec![0.0_f64; nv];
    for u in 0..nv { vt[u] = frames[u].sqrt_g * dec.vol[u]; }
    // edge sums for the exact constant-mode conservation
    let mut int_s1 = vec![0.0_f64; nv];
    let mut conf_int = vec![0.0_f64; nv];
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let s1c = om(xm) * dec.star1[eid];
        int_s1[u] += dec.star1[eid];
        int_s1[v] += dec.star1[eid];
        conf_int[u] += s1c;
        conf_int[v] += s1c;
    }
    let mut h = vec![Cpx::zero(); n * n];
    let u2id = [[Cpx::new(1.0, 0.0), Cpx::zero()], [Cpx::zero(), Cpx::new(1.0, 0.0)]];
    // diagonal
    for u in 0..nv {
        let ext = (dec.diag_sum[u] - int_s1[u]).max(0.0);
        let diag_conf = conf_int[u] + om(dec.pos[u]) * ext;
        let d = m0v() + 0.5 * rwl() * diag_conf / vt[u];
        for a in 0..4 {
            h[(4 * u + a) * n + (4 * u + a)] = Cpx::new(if a < 2 { d } else { -d }, 0.0);
        }
    }
    // off-diagonal: kinetic (original star1) + 1-hop conformal Wilson (star1_conf)
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let dx = dec.pos[v].sub(dec.pos[u]);
        let s1 = dec.star1[eid];
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let s1c = om(xm) * s1;
        for (a, b, dir) in [(u, v, 1.0_f64), (v, u, -1.0_f64)] {
            let u2d = if dir > 0.0 { u2[eid] } else { u2_dagger(u2[eid]) };
            let u4 = u4_from_u2(&u2d);
            let dxo = if dir > 0.0 { dx } else { dx.scale(-1.0) };
            // kinetic part (same as edge_block)
            let mut ku = m4zero();
            let mut kv = m4zero();
            for aa in 0..3 {
                let mut cu = 0.0_f64;
                let mut cv = 0.0_f64;
                for i in 0..3 {
                    cu += frames[a].e_inv[aa][i] * comp(dxo, i);
                    cv += frames[b].e_inv[aa][i] * comp(dxo, i);
                }
                cu *= frames[a].sqrt_g;
                cv *= frames[b].sqrt_g;
                if cu != 0.0 || cv != 0.0 {
                    for r in 0..4 {
                        for c in 0..4 {
                            let al = alpha_entry(aa, r, c);
                            if al.re != 0.0 || al.im != 0.0 {
                                ku[r][c] = ku[r][c].add(al.scale(cu));
                                kv[r][c] = kv[r][c].add(al.scale(cv));
                            }
                        }
                    }
                }
            }
            let ksum = m4add(&m4mul(&ku, &u4), &m4mul(&u4, &kv));
            let pref = s1 / (2.0 * (vt[a] * vt[b]).sqrt());
            let wpref = -(0.5 * rwl() * s1c) / (vt[a] * vt[b]).sqrt();
            let ub = m4_beta_right(&u4);
            for r in 0..4 {
                for c in 0..4 {
                    let kin = Cpx::new(ksum[r][c].im, -ksum[r][c].re).scale(0.5 * pref);
                    let blk = kin.add(ub[r][c].scale(wpref));
                    h[(4 * a + r) * n + (4 * b + c)] = blk;
                }
            }
        }
    }
    let _ = u2id;
    h
}

/// 2-hop assembly with a general conformal omega (for the G3-2e counter-test).
fn e3_two_hop_conf(dec: &DecComplex, om: &dyn Fn(Vec3) -> f64) -> Vec<Cpx> {
    set_rw(10.0);
    set_wc(Vec3::zero());
    let frames: Vec<FrameAt> = dec.pos.iter().map(|&x| frame_from_delta_g(e3_dg_conf(x, om))).collect();
    let frame_of = |x: Vec3| frame_from_delta_g(e3_dg_conf(x, om));
    let u2: Vec<[[Cpx; 2]; 2]> = dec.edges.iter().map(|&(u, v)| {
        magnus_u2(&frame_of, dec.pos[u], dec.pos[v].sub(dec.pos[u]))
    }).collect();
    assemble_h_from_frames(dec, &frames, &u2)
}

fn e3_s_ee(dec: &DecComplex, h: &[Cpx], x0: Vec3, rho: f64) -> (f64, usize) {
    let n = 4 * dec.pos.len();
    let (ev, vc) = hermitian_eigen(h, n);
    e3_entropy(dec, &ev, &vc, x0, rho)
}

fn exp3b_v3() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 Phase 12 Wave 3 Part B v3 (Exp 3B: 1-hop conformal Wilson)");
    println!("=========================================================================\n");
    set_m0(0.05);
    set_rwl(1.0);

    // ---- G3-2e(a): constant Omega0 = phi^-1 flat-space test ----
    {
        let om0 = 1.0 / PHI;
        let flat = |_: Vec3| 1.0_f64;
        let const_om = |_: Vec3| om0;
        // flat reference
        let dec_ref = build_dec_complex(e3_gen(6.8, W_PERP, Vec3::zero(), 0.0, Vec3::zero()), 4.0, "E8/H3");
        let h_ref = e3_one_hop_conf(&dec_ref, &flat);
        let (s_ref, n_ref) = e3_s_ee(&dec_ref, &h_ref, Vec3::zero(), 2.0);
        // scaled flat space
        let dec_s = build_dec_complex(e3_gen(6.8 / om0, W_PERP / om0, Vec3::zero(), 0.0, Vec3::zero()), 4.0 / om0, "E8/H3");
        let h1 = e3_one_hop_conf(&dec_s, &const_om);
        let (s1, n1) = e3_s_ee(&dec_s, &h1, Vec3::zero(), 2.0 / om0);
        let h2 = e3_two_hop_conf(&dec_s, &const_om);
        let (s2, _n2) = e3_s_ee(&dec_s, &h2, Vec3::zero(), 2.0 / om0);
        println!("[G3-2e a] Omega0 = phi^-1 = {:.9}: V = {} (ref {}), rho = {:.6}",
                 om0, dec_s.pos.len(), dec_ref.pos.len(), 2.0 / om0);
        println!("[G3-2e a]   1-hop dS/S0 = {:+.3e} (< 1e-12?) -> {}", s1 / s_ref - 1.0,
                 if (s1 / s_ref - 1.0).abs() < 1e-12 { "PASS" } else { "CHECK" });
        println!("[G3-2e a]   2-hop dS/S0 = {:+.6} (fake drift)", s2 / s_ref - 1.0);
        let _ = n_ref; let _ = n1;
    }

    // ---- G3-2e(b): Omega0 = 0.961538 flat-space, 4 phases x 3 centres ----
    {
        let om0 = 1.0 / 1.04_f64; // Omega at r = 2 for K = +0.04: 1/(1+0.04) = 0.961538
        let flat = |_: Vec3| 1.0_f64;
        let const_om = |_: Vec3| om0;
        let centers = [Vec3::new(0.23, 0.29, 0.17), Vec3::new(-0.27, 0.19, 0.25), Vec3::new(0.15, -0.31, 0.21)];
        let ph0 = [Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53), Vec3::new(-0.61, 0.47, 0.79)];
        let mut d1_sum = 0.0_f64;
        let mut d2_sum = 0.0_f64;
        let mut cnt = 0usize;
        for q in 0..4 {
            let wb = W_PERP * PHI.powf(q as f64 / 4.0);
            for x in 0..3 {
                let c0 = ph0[x].scale(wb / W_PERP);
                // reference flat
                let dec_r = build_dec_complex(e3_gen(6.8, wb, c0, 0.0, centers[x]), 4.0, "E8/H3");
                let hr = e3_one_hop_conf(&dec_r, &flat);
                let (sr, _) = e3_s_ee(&dec_r, &hr, centers[x], 2.0);
                // scaled coordinate flat space with constant omega
                let dec_s = build_dec_complex(e3_gen(6.8 / om0, wb / om0, c0, 0.0, centers[x].scale(1.0 / om0)), 4.0 / om0, "E8/H3");
                let x0s = centers[x].scale(1.0 / om0);
                let h1 = e3_one_hop_conf(&dec_s, &const_om);
                let (s1, _) = e3_s_ee(&dec_s, &h1, x0s, 2.0 / om0);
                let h2 = e3_two_hop_conf(&dec_s, &const_om);
                let (s2, _) = e3_s_ee(&dec_s, &h2, x0s, 2.0 / om0);
                d1_sum += s1 / sr - 1.0;
                d2_sum += s2 / sr - 1.0;
                cnt += 1;
            }
        }
        println!("[G3-2e b] Omega0 = {:.9} (K=+0.04 boundary), {} samples:", om0, cnt);
        println!("[G3-2e b]   1-hop <dS/S0> = {:+.3e} -> {}", d1_sum / cnt as f64,
                 if (d1_sum / cnt as f64).abs() < 1e-12 { "PASS" } else { "CHECK" });
        println!("[G3-2e b]   2-hop <dS/S0> = {:+.6} (fake drift, expected ~ -1.7%)", d2_sum / cnt as f64);
        if std::env::var("P6_E3B_GATES").is_ok() { return; }
    }

    // ---- main scan with the 1-hop conformal operator ----
    let r_ents = [1.80_f64, 1.90, 2.00, 2.10, 2.20];
    let centers = [Vec3::new(0.23, 0.29, 0.17), Vec3::new(-0.27, 0.19, 0.25), Vec3::new(0.15, -0.31, 0.21)];
    let ph0 = [Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53), Vec3::new(-0.61, 0.47, 0.79)];
    let wbs: Vec<f64> = (0..4).map(|q| W_PERP * PHI.powf(q as f64 / 4.0)).collect();
    let nq = 4usize;
    let nx = 3usize;
    // K = 0 reference with the 1-hop operator
    let mut s0 = vec![vec![vec![(0.0_f64, 0usize); 5]; nx]; nq];
    for q in 0..nq {
        for x in 0..nx {
            let c0 = ph0[x].scale(wbs[q] / W_PERP);
            let dec = build_dec_complex(e3_gen(6.8, wbs[q], c0, 0.0, centers[x]), 4.0, "E8/H3");
            let h = e3_one_hop_conf(&dec, &|_: Vec3| 1.0);
            let n = 4 * dec.pos.len();
            let (ev, vc) = hermitian_eigen(&h, n);
            for ri in 0..5 {
                let rho = e3_rho_star_ent(0.0, r_ents[ri]);
                s0[q][x][ri] = e3_entropy(&dec, &ev, &vc, centers[x], rho);
            }
        }
    }
    let ks_scan = [-0.04_f64, -0.02, 0.02, 0.04];
    let mut rows: Vec<(f64, f64, f64, f64, f64, f64)> = Vec::new(); // K, dA, Nfrz, dSf, Na, dSa
    let mut sem_a: Vec<f64> = Vec::new();
    let mut per_kr: Vec<(f64, f64, f64)> = Vec::new(); // K, R, dSa
    let mut per_r_samples: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 5]; // for each R: (dA,dS) over K
    for &k in &ks_scan {
        let rho_r: Vec<f64> = r_ents.iter().map(|&r| e3_rho_star_ent(k, r)).collect();
        let da_r: Vec<f64> = r_ents.iter().map(|&r| e3_da_ent(k, r)).collect();
        let tasks: Vec<(usize, usize)> = (0..nq).flat_map(|q| (0..nx).map(move |x| (q, x))).collect();
        let wbsr = &wbs;
        let rhor = &rho_r;
        let centers_r = &centers;
        let ph0r = &ph0;
        let res: Vec<(Vec<(f64, usize)>, Vec<(f64, usize)>)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for &(q, x) in &tasks {
                let wq = wbsr[q];
                let c0 = ph0r[x].scale(wq / W_PERP);
                let x0 = centers_r[x];
                hs.push(sc.spawn(move || {
                    let omx = move |p: Vec3| e3_omega(p.sub(x0).norm(), k);
                    let dec_f = build_dec_complex(e3_gen(6.8, wq, c0, 0.0, x0), 4.0, "E8/H3");
                    let hf = e3_one_hop_conf(&dec_f, &omx);
                    let nf = 4 * dec_f.pos.len();
                    let (evf, vcf) = hermitian_eigen(&hf, nf);
                    let frz: Vec<(f64, usize)> = (0..5).map(|ri| e3_entropy(&dec_f, &evf, &vcf, x0, rhor[ri])).collect();
                    let dec_a = build_dec_complex(e3_gen(6.8, wq, c0, k, x0), 4.0, "E8/H3");
                    let ha = e3_one_hop_conf(&dec_a, &omx);
                    let na = 4 * dec_a.pos.len();
                    let (eva, vca) = hermitian_eigen(&ha, na);
                    let ada: Vec<(f64, usize)> = (0..5).map(|ri| e3_entropy(&dec_a, &eva, &vca, x0, rhor[ri])).collect();
                    (frz, ada)
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut dsf_sum = 0.0_f64;
        let mut dsa_sum = 0.0_f64;
        let mut dsa_sq = 0.0_f64;
        let mut nf_sum = 0.0_f64;
        let mut na_sum = 0.0_f64;
        let mut ns = 0usize;
        let mut per_r_dsa = vec![0.0_f64; 5];
        for (ci, (frz, ada)) in res.iter().enumerate() {
            let q = tasks[ci].0;
            let x = tasks[ci].1;
            for ri in 0..5 {
                let (s0v, n0v) = s0[q][x][ri];
                let (sf, nf) = frz[ri];
                let (sa, na) = ada[ri];
                dsf_sum += sf / s0v - 1.0;
                let dsa = sa / s0v - 1.0;
                dsa_sum += dsa;
                dsa_sq += dsa * dsa;
                nf_sum += nf as f64 / n0v as f64;
                na_sum += na as f64 / n0v as f64;
                ns += 1;
                per_r_dsa[ri] += dsa;
            }
        }
        let nsf = ns as f64;
        let dsa_mean = dsa_sum / nsf;
        let sem = ((dsa_sq / nsf - dsa_mean * dsa_mean) / (nsf - 1.0).max(1.0)).sqrt();
        let da_mean: f64 = da_r.iter().sum::<f64>() / 5.0;
        rows.push((k, da_mean, nf_sum / nsf, dsf_sum / nsf, na_sum / nsf, dsa_mean));
        sem_a.push(sem);
        for ri in 0..5 {
            per_kr.push((k, r_ents[ri], per_r_dsa[ri] / (nq * nx) as f64));
            per_r_samples[ri].push((da_r[ri], per_r_dsa[ri] / (nq * nx) as f64));
        }
    }
    println!("\n[Exp3B-v3]   K      <dA/A0>[%]  <N_A/N0>_frz  <dS/S0>_frz[%]  <N_A/N0>_ada  <dS/S0>_ada[%]  SEM_ada");
    for (i, &(k, da, nf, dsf, na, dsa)) in rows.iter().enumerate() {
        println!("[Exp3B-v3] {:+.2}   {:+.5}      {:.5}        {:+.5}       {:.5}       {:+.5}       {:.2e}",
                 k, 100.0 * da, nf, 100.0 * dsf, na, 100.0 * dsa, sem_a[i]);
    }
    println!("[Exp3B-v3] +0.00   +0.00000      1.00000        +0.00000       1.00000       +0.00000       0.00e0");
    // fits
    let mut p5: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    for &(_k, da, _nf, _dsf, _na, dsa) in &rows { p5.push((da, dsa)); }
    // 25-point: use per_r_samples (per R over K) plus K=0 points
    let mut p25b: Vec<(f64, f64)> = Vec::new();
    for ri in 0..5 {
        p25b.push((0.0, 0.0));
        for &(da, dsa) in &per_r_samples[ri] { p25b.push((da, dsa)); }
    }
    let (g5, r25) = e3_fit(&p5);
    let (g25, r225) = e3_fit(&p25b);
    println!("\n[Exp3B-v3] Adaptive gamma_J: 5-point = {:+.6} (R^2 {:.6}); 25-point = {:+.6} (R^2 {:.6})",
             g5, r25, g25, r225);
    // per-R_ent 5-point slopes
    println!("[Exp3B-v3] per-R_ent 5-point gamma_J:");
    for ri in 0..5 {
        let mut pts: Vec<(f64, f64)> = vec![(0.0, 0.0)];
        for &(da, dsa) in &per_r_samples[ri] { pts.push((da, dsa)); }
        let (g, r2) = e3_fit(&pts);
        println!("[Exp3B-v3]   R_ent = {:.2}: gamma_J = {:+.6}, R^2 = {:.6}", r_ents[ri], g, r2);
    }
    println!("\n[exp3b-v3] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}


fn e3_scale_dec(dec: &DecComplex, f: f64) -> DecComplex {
    DecComplex {
        name: dec.name,
        pos: dec.pos.iter().map(|p| p.scale(f)).collect(),
        vol: dec.vol.iter().map(|v| v * f * f * f).collect(),
        edges: dec.edges.clone(),
        star1: dec.star1.iter().map(|s| s * f).collect(),
        diag_sum: dec.diag_sum.iter().map(|d| d * f).collect(),
        div_err: dec.div_err,
        mean_coord: dec.mean_coord,
    }
}

fn exp3b_g32e() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Exp 3B G3-2e: exact constant-Omega0 flat-space invariance (manual coordinate scaling)");
    println!("=========================================================================\n");
    set_m0(0.05);
    set_rwl(1.0);
    let flat = |_: Vec3| 1.0_f64;

    // (a) Omega0 = 1/phi
    {
        let om0 = 1.0 / PHI;
        let const_om = |_: Vec3| om0;
        let dec_r = build_dec_complex(e3_gen(6.8, W_PERP, Vec3::zero(), 0.0, Vec3::zero()), 4.0, "E8/H3");
        let h_ref = e3_one_hop_conf(&dec_r, &flat);
        let (s_ref, _) = e3_s_ee(&dec_r, &h_ref, Vec3::zero(), 2.0);
        let dec_s = e3_scale_dec(&dec_r, 1.0 / om0);
        let h1 = e3_one_hop_conf(&dec_s, &const_om);
        let (s1, _) = e3_s_ee(&dec_s, &h1, Vec3::zero(), 2.0 / om0);
        let h2 = e3_two_hop_conf(&dec_s, &const_om);
        let (s2, _) = e3_s_ee(&dec_s, &h2, Vec3::zero(), 2.0 / om0);
        println!("[G3-2e a] Omega0 = 1/phi = {:.9}, V = {} (ref {}), rho = {:.6}",
                 om0, dec_s.pos.len(), dec_r.pos.len(), 2.0 / om0);
        println!("[G3-2e a]   1-hop dS/S0 = {:+.3e} -> {}", s1 / s_ref - 1.0,
                 if (s1 / s_ref - 1.0).abs() < 1e-12 { "PASS" } else { "CHECK" });
        println!("[G3-2e a]   2-hop dS/S0 = {:+.6} (fake drift)", s2 / s_ref - 1.0);
    }

    // (b) + (c): 12 flat configs
    let om0 = 1.0 / 1.04_f64;
    let const_om = |_: Vec3| om0;
    let r_ents = [1.80_f64, 1.90, 2.00, 2.10, 2.20];
    let centers = [Vec3::new(0.23, 0.29, 0.17), Vec3::new(-0.27, 0.19, 0.25), Vec3::new(0.15, -0.31, 0.21)];
    let ph0 = [Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53), Vec3::new(-0.61, 0.47, 0.79)];
    let wbs: Vec<f64> = (0..4).map(|q| W_PERP * PHI.powf(q as f64 / 4.0)).collect();
    let tasks: Vec<(usize, usize)> = (0..4).flat_map(|q| (0..3).map(move |x| (q, x))).collect();
    let wbsr = &wbs;
    let res: Vec<([(f64, usize); 5], f64, f64)> = std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for &(q, x) in &tasks {
            let wb = wbsr[q];
            let c0 = ph0[x].scale(wb / W_PERP);
            let x0 = centers[x];
            hs.push(sc.spawn(move || {
                let dec_r = build_dec_complex(e3_gen(6.8, wb, c0, 0.0, x0), 4.0, "E8/H3");
                let h_ref = e3_one_hop_conf(&dec_r, &flat);
                let n = 4 * dec_r.pos.len();
                let (ev, vc) = hermitian_eigen(&h_ref, n);
                let mut refs = [(0.0_f64, 0usize); 5];
                for ri in 0..5 {
                    refs[ri] = e3_entropy(&dec_r, &ev, &vc, x0, r_ents[ri]);
                }
                let dec_s = e3_scale_dec(&dec_r, 1.0 / om0);
                let x0s = x0.scale(1.0 / om0);
                let h1 = e3_one_hop_conf(&dec_s, &const_om);
                let (s1, _) = e3_s_ee(&dec_s, &h1, x0s, 2.0 / om0);
                let h2 = e3_two_hop_conf(&dec_s, &const_om);
                let (s2, _) = e3_s_ee(&dec_s, &h2, x0s, 2.0 / om0);
                (refs, s1, s2)
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut d1 = 0.0_f64;
    let mut d2 = 0.0_f64;
    let m = res.len() as f64;
    let mut s0_bar = [0.0_f64; 5];
    let mut n0_bar = [0.0_f64; 5];
    for (refs, s1, s2) in &res {
        d1 += s1 / refs[2].0 - 1.0;
        d2 += s2 / refs[2].0 - 1.0;
        for ri in 0..5 { s0_bar[ri] += refs[ri].0; n0_bar[ri] += refs[ri].1 as f64; }
    }
    for ri in 0..5 { s0_bar[ri] /= m; n0_bar[ri] /= m; }
    println!("[G3-2e b] Omega0 = {:.9} (K=+0.04 boundary), {} samples:", om0, res.len());
    println!("[G3-2e b]   1-hop <dS/S0> = {:+.3e} -> {}", d1 / m,
             if (d1 / m).abs() < 1e-12 { "PASS" } else { "CHECK" });
    println!("[G3-2e b]   2-hop <dS/S0> = {:+.6} (fake drift)", d2 / m);

    // (c) flat K = 0 scaling diagnostic
    println!("\n[G3-2e c] flat K = 0 finite-radius scaling (12 flat configs):");
    println!("[G3-2e c]   R_ent   <N_A>    <S_0>        S0/(4 pi R^2)   A = 4 pi R^2");
    for ri in 0..5 {
        let a = 4.0 * PI * r_ents[ri] * r_ents[ri];
        println!("[G3-2e c]   {:.2}   {:6.2}  {:+.6e}   {:+.6e}   {:.6e}",
                 r_ents[ri], n0_bar[ri], s0_bar[ri], s0_bar[ri] / a, a);
    }
    // linear fit S0 = c2 A + c0
    let xs: Vec<f64> = r_ents.iter().map(|&r| 4.0 * PI * r * r).collect();
    let ys: Vec<f64> = (0..5).map(|ri| s0_bar[ri]).collect();
    let (c2, c0) = {
        let n = 5.0;
        let mx: f64 = xs.iter().sum::<f64>() / n;
        let my: f64 = ys.iter().sum::<f64>() / n;
        let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
        let sxy: f64 = xs.iter().zip(ys.iter()).map(|(x, y)| (x - mx) * (y - my)).sum();
        let c2 = sxy / sxx;
        let c0 = my - c2 * mx;
        (c2, c0)
    };
    let ratio2 = c2 * xs[2] / ys[2];
    // power law q = d ln S0 / d ln A
    let q = {
        let n = 5.0;
        let lx: Vec<f64> = xs.iter().map(|x| x.ln()).collect();
        let ly: Vec<f64> = ys.iter().map(|y| y.ln()).collect();
        let mx: f64 = lx.iter().sum::<f64>() / n;
        let my: f64 = ly.iter().sum::<f64>() / n;
        let sxx: f64 = lx.iter().map(|x| (x - mx).powi(2)).sum();
        let sxy: f64 = lx.iter().zip(ly.iter()).map(|(x, y)| (x - mx) * (y - my)).sum();
        sxy / sxx
    };
    println!("[G3-2e c] linear fit S0 = c2*A + c0: c2 = {:.6e}, c0 = {:.6e}, c2*A(2.0)/S0(2.0) = {:.5}",
             c2, c0, ratio2);
    println!("[G3-2e c] power law S0 ~ A^q: q = d(ln S0)/d(ln A) = {:.5}", q);
    println!("\n[exp3b-g32e] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}

// =============================================================================
// Exp 3B R1 audits: 1-hop LB convergence, real proper volume, per-radius SEM, wall scan
// =============================================================================

fn e3_lb_rayleigh(dec: &DecComplex, om: &dyn Fn(Vec3) -> f64, f: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (eid, &(u, v)) in dec.edges.iter().enumerate() {
        let xm = dec.pos[u].add(dec.pos[v]).scale(0.5);
        let df = f[v] - f[u];
        num += om(xm) * dec.star1[eid] * df * df;
    }
    for u in 0..dec.pos.len() {
        let o = om(dec.pos[u]);
        den += o * o * o * dec.vol[u] * f[u] * f[u];
    }
    num / den
}

fn e3_lb_cont(k: f64, r0: f64) -> f64 {
    // R_cont = int r^2 Om f'^2 / int r^2 Om^3 f^2, f = cos^2(pi r / (2 r0))
    let n = 4000usize;
    let h = r0 / n as f64;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..=n {
        let r = i as f64 * h;
        let om = e3_omega(r, k);
        let f = (0.5 * PI * r / r0).cos().powi(2);
        let fp = -(PI / (2.0 * r0)) * (PI * r / r0).sin();
        let wgt = if i == 0 || i == n { 1.0 } else if i % 2 == 0 { 2.0 } else { 4.0 };
        num += wgt * r * r * om * fp * fp;
        den += wgt * r * r * om * om * om * f * f;
    }
    (num * h / 3.0) / (den * h / 3.0)
}

fn e3_proper_vol(dec: &DecComplex, x0: Vec3, rho: f64, k: f64) -> f64 {
    let mut s = 0.0_f64;
    for u in 0..dec.pos.len() {
        let d = dec.pos[u].sub(x0).norm();
        if d <= rho + 1e-12 {
            let om = e3_omega(d, k);
            s += om * om * om * dec.vol[u];
        }
    }
    s
}

fn e3_r1_config(wq: f64, c0: Vec3, x0: Vec3, k: f64, r_int: f64, rho: &[f64], targets: Option<&[f64]>) -> (Vec<(f64, usize)>, Vec<(f64, usize)>, Vec<f64>, Vec<f64>, Vec<(f64, usize)>) {
    let r_box = r_int + 2.6;
    let dec_f = build_dec_complex(e3_gen(r_box, wq, c0, 0.0, x0), r_int, "E8/H3");
    let om = move |p: Vec3| e3_omega(p.sub(x0).norm(), k);
    let hf = e3_one_hop_conf(&dec_f, &om);
    let nf = 4 * dec_f.pos.len();
    let (evf, vcf) = hermitian_eigen(&hf, nf);
    let frz: Vec<(f64, usize)> = (0..rho.len()).map(|ri| e3_entropy(&dec_f, &evf, &vcf, x0, rho[ri])).collect();
    let vaf: Vec<f64> = (0..rho.len()).map(|ri| e3_proper_vol(&dec_f, x0, rho[ri], k)).collect();
    let dec_a = build_dec_complex(e3_gen(r_box, wq, c0, k, x0), r_int, "E8/H3");
    let om2 = move |p: Vec3| e3_omega(p.sub(x0).norm(), k);
    let ha = e3_one_hop_conf(&dec_a, &om2);
    let na = 4 * dec_a.pos.len();
    let (eva, vca) = hermitian_eigen(&ha, na);
    let ada: Vec<(f64, usize)> = (0..rho.len()).map(|ri| e3_entropy(&dec_a, &eva, &vca, x0, rho[ri])).collect();
    let vaa: Vec<f64> = (0..rho.len()).map(|ri| e3_proper_vol(&dec_a, x0, rho[ri], k)).collect();
    let mut ada_lock = Vec::new();
    if let Some(tg) = targets {
        for ri in 0..rho.len() {
            let mut lo = rho[ri] - 0.20;
            let mut hi = rho[ri] + 0.20;
            for _ in 0..44 {
                let mid = 0.5 * (lo + hi);
                if e3_proper_vol(&dec_a, x0, mid, k) < tg[ri] { lo = mid; } else { hi = mid; }
            }
            let rv = 0.5 * (lo + hi);
            ada_lock.push(e3_entropy(&dec_a, &eva, &vca, x0, rv));
        }
    }
    (frz, ada, vaf, vaa, ada_lock)
}

fn exp3b_r1() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 R1 must-do 4 (fixed): real proper volume lock, per-radius SEM and wall scan");
    println!("=========================================================================\n");
    set_m0(0.05);
    set_rwl(1.0);
    let ks_scan = [0.0_f64, -0.04, -0.02, 0.02, 0.04];
    let r_ents = [1.80_f64, 1.90, 2.00, 2.10, 2.20];
    let centers = [Vec3::new(0.23, 0.29, 0.17), Vec3::new(-0.27, 0.19, 0.25), Vec3::new(0.15, -0.31, 0.21)];
    let ph0 = [Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53), Vec3::new(-0.61, 0.47, 0.79)];
    let wbs: Vec<f64> = (0..4).map(|q| W_PERP * PHI.powf(q as f64 / 4.0)).collect();

    // (a) weak-form Rayleigh quotient convergence
    println!("[G-lb] 1-hop conformal Rayleigh quotient, K = +0.04, R0 = 3.0:");
    let r0 = 3.0_f64;
    let rc = e3_lb_cont(0.04, r0);
    let mut errs: Vec<(f64, f64)> = Vec::new();
    for &h in &[1.0_f64, 0.75, 0.50] {
        let base_pts = e3_gen(6.4 / h, W_PERP, Vec3::zero(), 0.0, Vec3::zero());
        let base = build_dec_complex(base_pts, 6.0 / h, "E8/H3");
        let dec = e3_scale_dec(&base, h);
        let om = |p: Vec3| e3_omega(p.norm(), 0.04);
        let f: Vec<f64> = dec.pos.iter().map(|p| { let r = p.norm(); if r < r0 { (0.5 * PI * r / r0).cos().powi(2) } else { 0.0 } }).collect();
        let rd = e3_lb_rayleigh(&dec, &om, &f);
        errs.push((h, (rd - rc).abs() / rc));
        println!("[G-lb] h = {:.2}: R_discrete = {:.8}, R_cont = {:.8}, rel err = {:.4e}", h, rd, rc, (rd - rc).abs() / rc);
    }
    if errs.len() == 3 {
        let p1 = (errs[0].1 / errs[1].1).ln() / (errs[0].0 / errs[1].0).ln();
        let p2 = (errs[1].1 / errs[2].1).ln() / (errs[1].0 / errs[2].0).ln();
        println!("[G-lb] fitted order: p(1.00->0.75) = {:.3}, p(0.75->0.50) = {:.3}", p1, p2);
    }
    if std::env::var("P6_E3B_LB").is_ok() { return; }

    // (b) main scan with real Voronoi volume lock
    let tasks: Vec<(usize, usize)> = (0..4).flat_map(|q| (0..3).map(move |x| (q, x))).collect();
    let wbsr = &wbs;
    let rho0: Vec<f64> = r_ents.iter().map(|&r| e3_rho_star_ent(0.0, r)).collect();
    let res0: Vec<(Vec<(f64, usize)>, Vec<(f64, usize)>, Vec<f64>, Vec<f64>, Vec<(f64, usize)>)> = std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for &(q, x) in &tasks {
            let wq = wbsr[q];
            let c0 = ph0[x].scale(wq / W_PERP);
            let x0 = centers[x];
            let rhor = &rho0;
            hs.push(sc.spawn(move || e3_r1_config(wq, c0, x0, 0.0, 4.0, rhor, None)));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut s0 = vec![vec![0.0_f64; 5]; 12];
    let mut v0_mean = vec![0.0_f64; 5];
    for (ci, (frz, ada, vaf, vaa, _)) in res0.iter().enumerate() {
        for ri in 0..5 { s0[ci][ri] = 0.5 * (frz[ri].0 + ada[ri].0); }
        let _ = (vaf, vaa);
    }
    for ri in 0..5 {
        let mut s = 0.0;
        for ci in 0..12 { s += res0[ci].2[ri]; }
        v0_mean[ri] = s / 12.0;
    }
    let mut ds_f = vec![vec![vec![0.0_f64; 5]; 12]; 4];
    let mut ds_a = vec![vec![vec![0.0_f64; 5]; 12]; 4];
    let mut ds_lock = vec![vec![vec![0.0_f64; 5]; 12]; 4];
    let mut da_r = vec![vec![0.0_f64; 5]; 4];
    for (ki, &k) in ks_scan.iter().enumerate().skip(1) {
        let rho: Vec<f64> = r_ents.iter().map(|&r| e3_rho_star_ent(k, r)).collect();
        for ri in 0..5 { da_r[ki - 1][ri] = e3_da_ent(k, r_ents[ri]); }
        let res: Vec<(Vec<(f64, usize)>, Vec<(f64, usize)>, Vec<f64>, Vec<f64>, Vec<(f64, usize)>)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for &(q, x) in &tasks {
                let wq = wbsr[q];
                let c0 = ph0[x].scale(wq / W_PERP);
                let x0 = centers[x];
                let rhor = &rho;
                let tgr = &v0_mean;
                hs.push(sc.spawn(move || e3_r1_config(wq, c0, x0, k, 4.0, rhor, Some(tgr))));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (ci, (frz, ada, vaf, vaa, lock)) in res.iter().enumerate() {
            for ri in 0..5 {
                ds_f[ki - 1][ci][ri] = frz[ri].0 / s0[ci][ri] - 1.0;
                ds_a[ki - 1][ci][ri] = ada[ri].0 / s0[ci][ri] - 1.0;
                ds_lock[ki - 1][ci][ri] = lock[ri].0 / s0[ci][ri] - 1.0;
                let _ = (vaf, vaa);
            }
        }
    }
    let mk_pts = |ds: &Vec<Vec<Vec<f64>>>, ri: usize, skip: Option<usize>| -> Vec<(f64, f64)> {
        let mut v = vec![(0.0, 0.0)];
        for ki in 0..4 {
            let mut s = 0.0; let mut n = 0;
            for c in 0..12 { if Some(c) == skip { continue; } s += ds[ki][c][ri]; n += 1; }
            v.push((da_r[ki][ri], s / n as f64));
        }
        v
    };
    let jack_se = |ds: &Vec<Vec<Vec<f64>>>, ri: usize| -> (f64, f64, f64) {
        let (g, r2) = e3_fit(&mk_pts(ds, ri, None));
        let mut jk = Vec::new();
        for j in 0..12 { jk.push(e3_fit(&mk_pts(ds, ri, Some(j))).0); }
        let jm = jk.iter().sum::<f64>() / 12.0;
        let se = ((11.0 / 12.0) * jk.iter().map(|x| (x - jm).powi(2)).sum::<f64>()).sqrt();
        (g, se, r2)
    };
    println!("\n[G-sem] per-radius 5-point gamma_J with jackknife SE (da_r fixed, adaptive unlocked):");
    for ri in 0..5 {
        let (g, se, r2) = jack_se(&ds_a, ri);
        println!("[G-sem] R_ent = {:.2}: gamma_J = {:+.4} +- {:.4} (R^2 = {:.4})", r_ents[ri], g, se, r2);
    }
    println!("\n[G-vor-lock] per-radius 5-point gamma_J after locking the real Voronoi volume (<0.1%):");
    for ri in 0..5 {
        let (g, se, r2) = jack_se(&ds_lock, ri);
        println!("[G-vor-lock] R_ent = {:.2}: gamma_J = {:+.4} +- {:.4} (R^2 = {:.4})", r_ents[ri], g, se, r2);
    }
    let mk5 = |ds: &Vec<Vec<Vec<f64>>>| -> Vec<(f64, f64)> {
        let mut v = vec![(0.0, 0.0)];
        for ki in 0..4 {
            let mut a = 0.0; let mut s = 0.0; let mut n = 0;
            for ri in 0..5 { for c in 0..12 { a += da_r[ki][ri]; s += ds[ki][c][ri]; n += 1; } }
            v.push((a / n as f64, s / n as f64));
        }
        v
    };
    let (g5a, r25a) = e3_fit(&mk5(&ds_a));
    let (g5l, r25l) = e3_fit(&mk5(&ds_lock));
    println!("[G-vor-lock] 5-radius pooled: unlocked gamma_J = {:+.4} (R^2 = {:.4}); locked gamma_J = {:+.4} (R^2 = {:.4})", g5a, r25a, g5l, r25l);

    // (c) wall scan with the r_int parameter and per-group S0
    println!("\n[G-wall] wall scan R_int in {{3.50, 4.00, 4.60}}, R_ent = 2.00, 4 phases x 1 centre:");
    for &r_int in &[3.50_f64, 4.00, 4.60] {
        let rho2 = e3_rho_star_ent(0.0, 2.0);
        let mut s0f = vec![0.0_f64; 4];
        let mut s0a = vec![0.0_f64; 4];
        for (pi, &wq) in wbs.iter().enumerate() {
            let c0 = ph0[0].scale(wq / W_PERP);
            let x0 = centers[0];
            let r = e3_r1_config(wq, c0, x0, 0.0, r_int, &[rho2; 5], None);
            s0f[pi] = r.0[0].0;
            s0a[pi] = r.1[0].0;
        }
        let mut ds_f = vec![0.0_f64; 4];
        let mut ds_a = vec![0.0_f64; 4];
        for (ki, &k) in ks_scan.iter().enumerate().skip(1) {
            let rho = e3_rho_star_ent(k, 2.0);
            for (pi, &wq) in wbs.iter().enumerate() {
                let c0 = ph0[0].scale(wq / W_PERP);
                let x0 = centers[0];
                let r = e3_r1_config(wq, c0, x0, k, r_int, &[rho; 5], None);
                ds_f[ki - 1] += r.0[0].0 / s0f[pi] - 1.0;
                ds_a[ki - 1] += r.1[0].0 / s0a[pi] - 1.0;
            }
            ds_f[ki - 1] /= 4.0;
            ds_a[ki - 1] /= 4.0;
        }
        let mut pf = vec![(0.0, 0.0)]; let mut pa = vec![(0.0, 0.0)];
        for ki in 0..4 { pf.push((e3_da_ent(ks_scan[ki + 1], 2.0), ds_f[ki])); pa.push((e3_da_ent(ks_scan[ki + 1], 2.0), ds_a[ki])); }
        let (gf, r2f) = e3_fit(&pf);
        let (ga, r2a) = e3_fit(&pa);
        println!("[G-wall] R_int = {:.2}: Frozen gamma_J = {:+.4} (R^2 = {:.4}); Adaptive gamma_J = {:+.4} (R^2 = {:.4})", r_int, gf, r2f, ga, r2a);
    }
    println!("\n[exp3b-r1] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}


fn e3_wall_cfg(wq: f64, c0: Vec3, x0: Vec3, k: f64, r_int: f64, rho: f64, tf: Option<f64>, ta: Option<f64>) -> (f64, f64, f64, f64, f64, f64) {
    let rb = r_int + 2.6;
    let dec_f = build_dec_complex(e3_gen(rb, wq, c0, 0.0, x0), r_int, "E8/H3");
    let omf = move |p: Vec3| e3_omega(p.sub(x0).norm(), k);
    let hf = e3_one_hop_conf(&dec_f, &omf);
    let nf = 4 * dec_f.pos.len();
    let (evf, vcf) = hermitian_eigen(&hf, nf);
    let sf = e3_entropy(&dec_f, &evf, &vcf, x0, rho).0;
    let vf = e3_proper_vol(&dec_f, x0, rho, k);
    let sfl = match tf {
        Some(t) => {
            let mut lo = rho - 0.20; let mut hi = rho + 0.20;
            for _ in 0..44 { let mid = 0.5 * (lo + hi); if e3_proper_vol(&dec_f, x0, mid, k) < t { lo = mid; } else { hi = mid; } }
            e3_entropy(&dec_f, &evf, &vcf, x0, 0.5 * (lo + hi)).0
        }
        None => sf,
    };
    let dec_a = build_dec_complex(e3_gen(rb, wq, c0, k, x0), r_int, "E8/H3");
    let oma = move |p: Vec3| e3_omega(p.sub(x0).norm(), k);
    let ha = e3_one_hop_conf(&dec_a, &oma);
    let na = 4 * dec_a.pos.len();
    let (eva, vca) = hermitian_eigen(&ha, na);
    let sa = e3_entropy(&dec_a, &eva, &vca, x0, rho).0;
    let va = e3_proper_vol(&dec_a, x0, rho, k);
    let sal = match ta {
        Some(t) => {
            let mut lo = rho - 0.20; let mut hi = rho + 0.20;
            for _ in 0..44 { let mid = 0.5 * (lo + hi); if e3_proper_vol(&dec_a, x0, mid, k) < t { lo = mid; } else { hi = mid; } }
            e3_entropy(&dec_a, &eva, &vca, x0, 0.5 * (lo + hi)).0
        }
        None => sa,
    };
    (sf, sa, sfl, sal, vf, va)
}

fn exp3b_wall_lock() {
    let t_all = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 R1 wall-lock: Frozen vs Adaptive proper-volume lock, R_ent = 2.00");
    println!("=========================================================================\n");
    set_m0(0.05);
    set_rwl(1.0);
    let ks = [0.0_f64, -0.04, -0.02, 0.02, 0.04];
    let centers = [Vec3::new(0.23, 0.29, 0.17), Vec3::new(-0.27, 0.19, 0.25), Vec3::new(0.15, -0.31, 0.21)];
    let ph0 = [Vec3::new(0.41, 0.73, 0.29), Vec3::new(0.83, -0.37, 0.53), Vec3::new(-0.61, 0.47, 0.79)];
    let wbs: Vec<f64> = (0..4).map(|q| W_PERP * PHI.powf(q as f64 / 4.0)).collect();
    let tasks: Vec<(usize, usize)> = (0..4).flat_map(|q| (0..3).map(move |x| (q, x))).collect();
    let wbsr = &wbs;
    for &r_int in &[3.50_f64, 4.00, 4.40] {
        let rho0 = e3_rho_star_ent(0.0, 2.0);
        let res0: Vec<(f64, f64, f64, f64, f64, f64)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for &(q, x) in &tasks {
                let wq = wbsr[q];
                let c0 = ph0[x].scale(wq / W_PERP);
                let x0 = centers[x];
                hs.push(sc.spawn(move || e3_wall_cfg(wq, c0, x0, 0.0, r_int, rho0, None, None)));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut s0f = vec![0.0_f64; 12]; let mut s0a = vec![0.0_f64; 12];
        let mut tgt_f = 0.0_f64; let mut tgt_a = 0.0_f64;
        for (ci, r) in res0.iter().enumerate() {
            s0f[ci] = r.0; s0a[ci] = r.1; tgt_f += r.4; tgt_a += r.5;
        }
        tgt_f /= 12.0; tgt_a /= 12.0;
        let mut ds_f = vec![vec![0.0_f64; 12]; 4]; let mut ds_a = vec![vec![0.0_f64; 12]; 4];
        let mut ds_fl = vec![vec![0.0_f64; 12]; 4]; let mut ds_al = vec![vec![0.0_f64; 12]; 4];
        let mut vrat_f = 0.0_f64; let mut vrat_a = 0.0_f64;
        for (ki, &k) in ks.iter().enumerate().skip(1) {
            let rho = e3_rho_star_ent(k, 2.0);
            let res: Vec<(f64, f64, f64, f64, f64, f64)> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for &(q, x) in &tasks {
                    let wq = wbsr[q];
                    let c0 = ph0[x].scale(wq / W_PERP);
                    let x0 = centers[x];
                    hs.push(sc.spawn(move || e3_wall_cfg(wq, c0, x0, k, r_int, rho, Some(tgt_f), Some(tgt_a))));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (ci, r) in res.iter().enumerate() {
                ds_f[ki - 1][ci] = r.0 / s0f[ci] - 1.0;
                ds_a[ki - 1][ci] = r.1 / s0a[ci] - 1.0;
                ds_fl[ki - 1][ci] = r.2 / s0f[ci] - 1.0;
                ds_al[ki - 1][ci] = r.3 / s0a[ci] - 1.0;
                vrat_f += r.4 / tgt_f - 1.0;
                vrat_a += r.5 / tgt_a - 1.0;
            }
            let _ = ki;
        }
        let da = |k: f64| e3_da_ent(k, 2.0);
        let pts = |ds: &Vec<Vec<f64>>, skip: Option<usize>| -> Vec<(f64, f64)> {
            let mut v = vec![(0.0, 0.0)];
            for ki in 0..4 {
                let mut s = 0.0; let mut n = 0;
                for c in 0..12 { if Some(c) == skip { continue; } s += ds[ki][c]; n += 1; }
                v.push((da(ks[ki + 1]), s / n as f64));
            }
            v
        };
        let fit_se = |ds: &Vec<Vec<f64>>| -> (f64, f64, f64) {
            let (g, r2) = e3_fit(&pts(ds, None));
            let mut jk = Vec::new();
            for j in 0..12 { jk.push(e3_fit(&pts(ds, Some(j))).0); }
            let jm = jk.iter().sum::<f64>() / 12.0;
            let se = ((11.0 / 12.0) * jk.iter().map(|x| (x - jm).powi(2)).sum::<f64>()).sqrt();
            (g, se, r2)
        };
        let (gf, sef, r2f) = fit_se(&ds_f);
        let (ga, sea, r2a) = fit_se(&ds_a);
        let (gfl, sefl, r2fl) = fit_se(&ds_fl);
        let (gal, seal, r2al) = fit_se(&ds_al);
        println!("[wall-lock] R_int = {:.2}: <V_locked/V0 - 1> frozen = {:+.4e}, adaptive = {:+.4e}", r_int, vrat_f / 48.0, vrat_a / 48.0);
        println!("[wall-lock] R_int = {:.2}: Frozen   unlocked {:+.4} +- {:.4} (R^2 {:.4}) | locked {:+.4} +- {:.4} (R^2 {:.4})", r_int, gf, sef, r2f, gfl, sefl, r2fl);
        println!("[wall-lock] R_int = {:.2}: Adaptive unlocked {:+.4} +- {:.4} (R^2 {:.4}) | locked {:+.4} +- {:.4} (R^2 {:.4})", r_int, ga, sea, r2a, gal, seal, r2al);
    }
    println!("\n[exp3b-wall-lock] COMPLETE, total wall time {:.1}s", t_all.elapsed().as_secs_f64());
}
