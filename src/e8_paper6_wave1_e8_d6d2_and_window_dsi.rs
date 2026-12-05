// Paper 6 / Phase 12 Wave 1: Exp 2A [G0-3] + Exp 3A four-window-shape DSI showdown.
// Single-file, zero-dependency Rust engine (rustc -O; no external crates).
//   Part A: E8^(1) = Glue_{Z2^2}(D6 + D2): 240/240 roots, rank-4 T^4 automorphism theorem.
//   Part B: ln(phi)-DSI amplitude for sphere / RTC / dodecahedron / icosahedron windows.
use std::collections::HashMap;
use std::time::Instant;

const PI: f64 = 3.14159265358979323846;
const PHI: f64 = 1.6180339887498948482;
const PHI_BAR: f64 = -0.6180339887498948;
const SQRT5: f64 = 2.2360679774997896964;
const W0: f64 = 0.80;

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

#[inline]
fn canonical_a0() -> f64 {
    let rho0 = (16.0 * PI / (15.0 * SQRT5)) * W0.powi(3);
    rho0.powf(-1.0 / 3.0)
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



/// Exp 0.1 deep dive: (1) geometry-only DSI scan (no diagonalisation);
/// (2) apples-to-apples 1-hop frozen vs T1 reconnection up to eps = 1.0.


// =============================================================================
// Section 2: E8 in doubled integer coordinates (x = X/2), 240 roots, rank-4 theorem
// =============================================================================

fn fib64(k: i64) -> i64 {
    if k == 0 { return 0; }
    if k > 0 {
        let (mut a, mut b) = (0i64, 1i64);
        for _ in 1..k { let c = a + b; a = b; b = c; }
        b
    } else {
        let f = fib64(-k);
        if (-k) % 2 == 0 { -f } else { f }
    }
}

fn is_in_e8(x: &[i64; 8]) -> bool {
    let parity = x[0].rem_euclid(2);
    if !x.iter().all(|&v| v.rem_euclid(2) == parity) { return false; }
    x.iter().sum::<i64>().rem_euclid(4) == 0
}

fn all_e8_roots() -> Vec<[i64; 8]> {
    let mut out = Vec::new();
    let total = 5usize.pow(8);
    for code in 0..total {
        let mut x = [0i64; 8];
        let mut c = code;
        let mut s2 = 0i64;
        for k in 0..8 {
            let d = (c % 5) as i64 - 2;
            c /= 5;
            x[k] = d;
            s2 += d * d;
        }
        if s2 == 8 && is_in_e8(&x) { out.push(x); }
    }
    out
}

/// Discriminant coset label {0, v, s, c} of one D-block (even/odd parity + sum mod 4).
fn coset_block(v: &[i64]) -> u8 {
    let par = v[0].rem_euclid(2);
    let sum = v.iter().sum::<i64>().rem_euclid(4);
    if par == 0 {
        if sum == 0 { 0 } else { 1 }       // 0 or v
    } else if sum == 2 { 2 } else { 3 }    // s or c
}

fn coset_name(c: u8) -> &'static str {
    match c { 0 => "0", 1 => "v", 2 => "s", _ => "c" }
}

/// D6 parallel / perpendicular projection in doubled coordinates (x = X/2).
fn d6_par_perp_doubled(x: &[i64; 6]) -> (Vec3, Vec3) {
    let ax = (x[0] - x[1]) as f64 / 2.0;
    let bx = (x[4] + x[5]) as f64 / 2.0;
    let ay = (x[2] - x[3]) as f64 / 2.0;
    let by = (x[0] + x[1]) as f64 / 2.0;
    let az = (x[4] - x[5]) as f64 / 2.0;
    let bz = (x[2] + x[3]) as f64 / 2.0;
    (
        Vec3::new(0.5 * (ax + bx * PHI), 0.5 * (ay + by * PHI), 0.5 * (az + bz * PHI)),
        Vec3::new(0.5 * (ax + bx * PHI_BAR), 0.5 * (ay + by * PHI_BAR), 0.5 * (az + bz * PHI_BAR)),
    )
}

/// D2 projection eigen-coordinates: t_par = phi^2 x + phi^-1 y, t_perp = phi^-1 x - phi^2 y.
fn d2_eigen(x7: &[i64; 2]) -> (f64, f64) {
    let x = x7[0] as f64 / 2.0;
    let y = x7[1] as f64 / 2.0;
    (PHI * PHI * x + (1.0 / PHI) * y, (1.0 / PHI) * x - PHI * PHI * y)
}

/// Rank-3 diagonal D6 map in doubled coordinates (no parity pre-rejection).
fn d6_diag_doubled(x: &[i64; 6], k1: i64, k2: i64, k3: i64) -> Option<[i64; 6]> {
    let ax = x[0] - x[1]; let bx = x[4] + x[5];
    let ay = x[2] - x[3]; let by = x[0] + x[1];
    let az = x[4] - x[5]; let bz = x[2] + x[3];
    let f = |k: i64| fib64(k);
    let axp = ax * f(k1 - 1) + bx * f(k1);
    let bxp = ax * f(k1) + bx * f(k1 + 1);
    let ayp = ay * f(k2 - 1) + by * f(k2);
    let byp = ay * f(k2) + by * f(k2 + 1);
    let azp = az * f(k3 - 1) + bz * f(k3);
    let bzp = az * f(k3) + bz * f(k3 + 1);
    let num = [byp + axp, byp - axp, bzp + ayp, bzp - ayp, bxp + azp, bxp - azp];
    if num.iter().any(|v| v.rem_euclid(2) != 0) { return None; }
    Some([num[0] / 2, num[1] / 2, num[2] / 2, num[3] / 2, num[4] / 2, num[5] / 2])
}

/// Full rank-4 map: D6 spatial block (k1,k2,k3) + D2 time block (k0) in doubled coordinates.
fn e8_apply_diag(x: &[i64; 8], k0: i64, k1: i64, k2: i64, k3: i64) -> Option<[i64; 8]> {
    let mut x6 = [0i64; 6];
    x6.copy_from_slice(&x[0..6]);
    let d6 = d6_diag_doubled(&x6, k1, k2, k3)?;
    let f0 = fib64(k0);
    let fm1 = fib64(k0 - 1);
    let a = 3 * f0 + 2 * fm1;
    let b = f0;
    let d = -f0 + 2 * fm1;
    let num6 = a * x[6] + b * x[7];
    let num7 = b * x[6] + d * x[7];
    if num6.rem_euclid(2) != 0 || num7.rem_euclid(2) != 0 { return None; }
    let mut out = [0i64; 8];
    out[..6].copy_from_slice(&d6);
    out[6] = num6 / 2;
    out[7] = num7 / 2;
    Some(out)
}

fn map_e8(x: &[i64; 8], k0: i64, k1: i64, k2: i64, k3: i64) -> Option<[i64; 8]> {
    let y = e8_apply_diag(x, k0, k1, k2, k3)?;
    if is_in_e8(&y) { Some(y) } else { None }
}

fn run_part_a() {
    println!("=========================================================================");
    println!("[Part A] Exp 2A [G0-3]: E8 = Glue_(Z2^2)(D6 + D2), 240 roots, rank-4 T^4");
    println!("=========================================================================");
    let t0 = Instant::now();
    let roots = all_e8_roots();
    assert_eq!(roots.len(), 240, "expected 240 E8 roots");
    let n_even = roots.iter().filter(|r| r.iter().all(|v| v.rem_euclid(2) == 0)).count();
    let n_odd = roots.len() - n_even;
    assert_eq!(n_even, 112, "integer roots");
    assert_eq!(n_odd, 128, "half-integer roots");
    println!("[G0-3a] E8 roots: {} total ({} all-even + {} all-odd), is_in_e8 enforced", roots.len(), n_even, n_odd);

    // coset census
    let mut count = HashMap::new();
    for r in &roots {
        let c6 = coset_block(&r[0..6]);
        let c2 = coset_block(&r[6..8]);
        *count.entry((c6, c2)).or_insert(0usize) += 1;
    }
    let d6_pure = count.get(&(0, 0)).copied().unwrap_or(0);
    let vv = count.get(&(1, 1)).copied().unwrap_or(0);
    let ss = count.get(&(2, 2)).copied().unwrap_or(0);
    let cc = count.get(&(3, 3)).copied().unwrap_or(0);
    println!("[G0-3b] coset census: (0,0) total = {} (D6-pure 60 + D2-pure 4), (v,v) = {}, (s,s) = {}, (c,c) = {}",
             d6_pure, vv, ss, cc);
    assert_eq!(d6_pure, 64, "(0,0) sector");
    assert_eq!(vv, 48, "(v,v) sector");
    assert_eq!(ss, 64, "(s,s) sector");
    assert_eq!(cc, 64, "(c,c) sector");
    for (c6, c2) in [(0u8,0u8),(1,1),(2,2),(3,3)] {
        let n = count.get(&(c6, c2)).copied().unwrap_or(0);
        let tag = if c6 == 0 { "0" } else { coset_name(c6) };
        println!("[G0-3b]   coset (D6,D2) = ({},{}) : {} roots", tag, tag, n);
    }

    // positive tests
    let cases: [(i64, i64, i64, i64, &str); 7] = [
        (1, 1, 1, 1, "isotropic conformal"),
        (-3, 3, 0, 0, "Schwarzschild |g_tt g_rr| = 1"),
        (0, 3, -3, 0, "pure spatial GW shear"),
        (0, 0, 0, 3, "pure z-axis spatial scaling"),
        (-2, 1, 1, 1, "isotropic redshift + expansion"),
        (1, 1, 1, -2, "minimal spatial shear + time phi"),
        (3, 0, 0, 0, "pure time redshift phi^3"),
    ];
    let mut all_ok = true;
    for &(k0, k1, k2, k3, label) in &cases {
        let mut mapped = Vec::with_capacity(240);
        let mut ok = 0usize;
        for r in &roots {
            if let Some(y) = e8_apply_diag(r, k0, k1, k2, k3) {
                if is_in_e8(&y) {
                    mapped.push(y);
                    ok += 1;
                }
            }
        }
        let uniq: std::collections::HashSet<[i64; 8]> = mapped.iter().cloned().collect();
        let det = if (k0 + k1 + k2 + k3).rem_euclid(2) == 0 { 1 } else { -1 };
        // projection checks on all mapped roots
        let mut max_sp = 0.0_f64;
        let mut max_tp = 0.0_f64;
        let mut max_tperp = 0.0_f64;
        for r in &roots {
            if let Some(y) = map_e8(r, k0, k1, k2, k3) {
                let mut r6 = [0i64; 6];
                r6.copy_from_slice(&r[0..6]);
                let mut y6 = [0i64; 6];
                y6.copy_from_slice(&y[0..6]);
                let (p, _) = d6_par_perp_doubled(&r6);
                let (pd, _) = d6_par_perp_doubled(&y6);
                let ex = [PHI.powi(k1 as i32), PHI.powi(k2 as i32), PHI.powi(k3 as i32)];
                let ex = [ex[0] * p.x, ex[1] * p.y, ex[2] * p.z];
                max_sp = max_sp.max((pd.x - ex[0]).abs()).max((pd.y - ex[1]).abs()).max((pd.z - ex[2]).abs());
                let mut r2 = [0i64; 2];
                r2.copy_from_slice(&r[6..8]);
                let mut y2 = [0i64; 2];
                y2.copy_from_slice(&y[6..8]);
                let (tp, tq) = d2_eigen(&r2);
                let (tp2, tq2) = d2_eigen(&y2);
                let fp = PHI.powi(k0 as i32);
                let fq = PHI_BAR.powi(k0 as i32);
                max_tp = max_tp.max((tp2 - fp * tp).abs());
                max_tperp = max_tperp.max((tq2 - fq * tq).abs());
            }
        }
        let pass = ok == 240 && uniq.len() == 240 && max_sp < 1e-12 && max_tp < 1e-12 && max_tperp < 1e-12;
        all_ok &= pass;
        println!("[G0-3c] ({:2},{:2},{:2},{:2}) {:<38} mapped {}/240, unique {}, det = {:+}, max|dpar| = {:.2e}, max|dt_par| = {:.2e}, max|dt_perp| = {:.2e} -> {}",
                 k0, k1, k2, k3, label, ok, uniq.len(), det, max_sp, max_tp, max_tperp,
                 if pass { "PASS" } else { "FAIL" });
    }

    // permutation table for (1,1,1,1)
    let mut perm = HashMap::new();
    for r in &roots {
        if let Some(y) = map_e8(r, 1, 1, 1, 1) {
            let a = (coset_block(&r[0..6]), coset_block(&r[6..8]));
            let b = (coset_block(&y[0..6]), coset_block(&y[6..8]));
            *perm.entry((a, b)).or_insert(0usize) += 1;
        }
    }
    println!("[G0-3d] (1,1,1,1) coset permutation table:");
    for (a, b) in [((0u8,0u8),(0u8,0u8)), ((1,1),(3,3)), ((3,3),(2,2)), ((2,2),(1,1))] {
        let n = perm.get(&(a, b)).copied().unwrap_or(0);
        println!("[G0-3d]   ({},{}) -> ({},{}) : {} roots", coset_name(a.0), coset_name(a.1), coset_name(b.0), coset_name(b.1), n);
    }
    let p00 = perm.get(&((0,0),(0,0))).copied().unwrap_or(0);
    let pvc = perm.get(&((1,1),(3,3))).copied().unwrap_or(0);
    let pcs = perm.get(&((3,3),(2,2))).copied().unwrap_or(0);
    let psv = perm.get(&((2,2),(1,1))).copied().unwrap_or(0);
    assert_eq!(p00, 64, "(0,0) fixed");
    assert_eq!(pvc, 48, "(v,v) -> (c,c)");
    assert_eq!(pcs, 64, "(c,c) -> (s,s)");
    assert_eq!(psv, 64, "(s,s) -> (v,v)");

    // negative controls: independent scaling must fail on the glue roots
    println!("[G0-3e] negative controls (time/space locked by the 176 glue roots):");
    for &(k0, k1, k2, k3) in &[(1i64,0i64,0i64,0i64), (0,1,1,1), (1,2,2,2)] {
        let mut n00 = 0usize;
        let mut n_glue = 0usize;
        for r in &roots {
            let c6 = coset_block(&r[0..6]);
            let c2 = coset_block(&r[6..8]);
            if c6 != c2 { continue; }
            if map_e8(r, k0, k1, k2, k3).is_some() {
                if c6 == 0 { n00 += 1; } else { n_glue += 1; }
            }
        }
        let ok = n00 == 64 && n_glue == 0;
        println!("[G0-3e] ({:2},{:2},{:2},{:2}): (0,0) pass {}/64, glue pass {}/176 -> {}",
                 k0, k1, k2, k3, n00, n_glue, if ok { "PASS (locked)" } else { "FAIL" });
        all_ok &= ok;
    }
    println!("[G0-3] {}: rank-4 Z^4 theorem and glue locking ({:.1}s)\n",
             if all_ok { "PASS" } else { "FAIL" }, t0.elapsed().as_secs_f64());
    if !all_ok { std::process::exit(1); }
}


// =============================================================================
// Section 3: window shapes (sphere / RTC / dodecahedron / icosahedron)
// =============================================================================

#[derive(Clone)]
enum ShapeKind {
    Sphere,
    Poly(Vec<Vec3>),
}

#[derive(Clone)]
struct WindowShape {
    kind: ShapeKind,
    h: f64,
    r_circ: f64,
}

impl WindowShape {
    fn inside(&self, q: Vec3) -> bool {
        match &self.kind {
            ShapeKind::Sphere => q.norm2() <= self.h * self.h + 1e-12,
            ShapeKind::Poly(ns) => ns.iter().all(|&n| n.dot(q).abs() <= self.h + 1e-12),
        }
    }
}

fn poly_circumradius(ns: &[Vec3], h: f64) -> f64 {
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

fn poly_volume(ns: &[Vec3], h: f64) -> f64 {
    let r = poly_circumradius(ns, h);
    let half = 3.0 * r + 1.0;
    let mut poly = ConvexPoly::cube(Vec3::zero(), half);
    for (idx, &n) in ns.iter().enumerate() {
        poly.clip_halfspace(n.scale(h), n, 2 * idx + 1);
        poly.clip_halfspace(n.scale(-h), n.scale(-1.0), 2 * idx + 2);
    }
    let (vol, _) = poly.extract_cell_data(Vec3::zero());
    vol
}

fn window_volume(kind: &ShapeKind, h: f64) -> f64 {
    match kind {
        ShapeKind::Sphere => 4.0 / 3.0 * PI * h * h * h,
        ShapeKind::Poly(ns) => poly_volume(ns, h),
    }
}

fn make_win(kind: ShapeKind, h: f64) -> WindowShape {
    let r_circ = match &kind {
        ShapeKind::Sphere => h,
        ShapeKind::Poly(ns) => poly_circumradius(ns, h),
    };
    WindowShape { kind, h, r_circ }
}

// =============================================================================
// Section 4: D6 generator with an arbitrary central-symmetric window
// =============================================================================

fn generate_d6_window(
    r_box: f64,
    par_scale: [f64; 3],
    c_perp: Vec3,
    win: &WindowShape,
    steps: &[[i32; 6]],
) -> Vec<(Vec3, [i32; 6])> {
    let a0 = canonical_a0();
    let min_ps = par_scale[0].min(par_scale[1]).min(par_scale[2]);
    let r_raw_max = r_box * a0 / min_ps;
    let w_raw_max = win.r_circ;
    let r_bfs2 = (r_raw_max + 2.0).powi(2);
    let w_bfs2 = (w_raw_max + 2.0).powi(2);
    let r_box2 = r_box * r_box + 1e-12;
    let seed = d6_seed_for_cperp(c_perp);
    let mut visited: std::collections::HashSet<[i32; 6]> = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<[i32; 6]> = std::collections::VecDeque::new();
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
        if p_prop.norm2() <= r_box2 && win.inside(perp.sub(c_perp)) {
            out.push((p_prop, cur));
        }
        for st in steps {
            let mut nxt = [0i32; 6];
            for k in 0..6 { nxt[k] = cur[k] + st[k]; }
            if visited.contains(&nxt) { continue; }
            let (npar, nperp) = d6_to_par_perp(nxt);
            if npar.norm2() <= r_bfs2 && nperp.sub(c_perp).norm2() <= w_bfs2 {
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

// =============================================================================
// Section 5: Voronoi DEC (no face storage) and statistics
// =============================================================================

struct DecComplex {
    pos: Vec<Vec3>,
    vol: Vec<f64>,
    edges: Vec<(usize, usize)>,
    diag_sum: Vec<f64>,
}

fn build_dec_complex_seq(pts_with_id: &[(Vec3, [i32; 6])], r_int: f64) -> DecComplex {
    let n_pts = pts_with_id.len();
    let is_int_v: Vec<bool> = pts_with_id.iter().map(|(p, _)| p.norm() <= r_int + 1e-12).collect();
    let int_v: Vec<usize> = (0..n_pts).filter(|&i| is_int_v[i]).collect();
    let n_v = int_v.len();
    let mut vol_all = vec![1.0_f64; n_pts];
    let mut cell_faces: Vec<Vec<(usize, f64, Vec3)>> = vec![Vec::new(); n_pts];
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
        vol_all[i] = vol;
        cell_faces[i] = faces;
    }
    let mut edge_area_acc: std::collections::HashMap<(usize, usize), (f64, usize)> = std::collections::HashMap::new();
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
    let mut vol = Vec::with_capacity(n_v);
    let mut diag_int = vec![0.0_f64; n_v];
    for &i in &int_v {
        pos.push(pts_with_id[i].0);
        vol.push(vol_all[i]);
        diag_int[v_to_int[i]] = diag_sum[i];
    }
    let mut edges = Vec::with_capacity(edges_orig.len());
    for &(u, v) in &edges_orig {
        let (_asum, _cnt) = edge_area_acc[&(u, v)];
        let ui = v_to_int[u];
        let vi = v_to_int[v];
        edges.push(if ui < vi { (ui, vi) } else { (vi, ui) });
    }
    DecComplex { pos, vol, edges, diag_sum: diag_int }
}

fn par_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], nthreads: usize, f: F) -> Vec<R> {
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

/// 32 inversion-symmetric generic phason shifts, uniform in a ball of given radius.
fn dsi_shifts_ball(n: usize, radius: f64) -> Vec<Vec3> {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut half = Vec::with_capacity(n / 2);
    for _ in 0..(n / 2) {
        let u1 = next();
        let u2 = next();
        let u3 = next();
        let z = 2.0 * u1 - 1.0;
        let phi = 2.0 * PI * u2;
        let rho = (1.0 - z * z).sqrt();
        let r = radius * u3.cbrt();
        half.push(Vec3::new(r * rho * phi.cos(), r * rho * phi.sin(), r * z));
    }
    let mut out = Vec::with_capacity(n);
    for &c in &half { out.push(c); out.push(c.scale(-1.0)); }
    out
}

fn dft_amp_phase(vals: &[f64]) -> (f64, f64, f64) {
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
    (mean, a1 / mean.abs(), im.atan2(re))
}

fn dft_a1_pub(vals: &[f64]) -> (f64, f64, f64) {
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

fn shape_normals() -> Vec<(&'static str, ShapeKind)> {
    let mut q_ax: Vec<Vec3> = Vec::with_capacity(6);
    for k in 0..6 {
        let mut e = [0i32; 6];
        e[k] = 1;
        let (_, perp) = d6_to_par_perp(e);
        q_ax.push(perp);
    }
    // RTC: 15 C2 normals
    let mut rtc = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            rtc.push(q_ax[i].cross(q_ax[j]).unit());
        }
    }
    // dodecahedron: 6 C5 normals
    let dodec: Vec<Vec3> = q_ax.iter().map(|&q| q.unit()).collect();
    // icosahedron: 10 pairs of C3 normals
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
    // symmetry check: every icosa normal has the same multiset of |n . q_k|
    let mut ref_mult: Option<Vec<f64>> = None;
    for &n in &icosa {
        let mut m: Vec<f64> = q_ax.iter().map(|&q| n.dot(q).abs()).collect();
        m.sort_by(|a, b| a.partial_cmp(b).unwrap());
        match &ref_mult {
            None => ref_mult = Some(m),
            Some(r) => {
                let dmax = r.iter().zip(m.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
                assert!(dmax < 1e-12, "icosa normal symmetry broken: {}", dmax);
            }
        }
    }
    vec![
        ("Sphere", ShapeKind::Sphere),
        ("RTC", ShapeKind::Poly(rtc)),
        ("Dodeca", ShapeKind::Poly(dodec)),
        ("Icosa", ShapeKind::Poly(icosa)),
    ]
}

fn run_part_b() {
    println!("=========================================================================");
    println!("[Part B] Exp 3A: four I_h window shapes at identical unit proper density");
    println!("=========================================================================");
    let t0 = Instant::now();
    let nthreads: usize = std::env::var("P6_NTHREADS").ok().and_then(|x| x.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(8));
    let steps = build_d6_bfs_steps();
    let ln_phi = PHI.ln();
    let r_int = 4.50_f64;
    let r_box = 7.50_f64;
    let n_per = 8usize;
    let m_ph = 32usize;
    let v_target = 4.0 / 3.0 * PI * W0 * W0 * W0;
    println!("[Exp3A] R_int = {:.2}, R_box = {:.2}, M_ph = {}, V_target = {:.11e}", r_int, r_box, m_ph, v_target);

    // ---- [G0-4] phase-invariance self-check (sphere radius shift) ----
    {
        let w0p = W0 * PHI.powf(0.25);
        let k = w0p / W0;
        let shifts = dsi_shifts_ball(m_ph, 1.2);
        let run = |h0: f64, scale_k: f64, label: &str| -> (f64, f64, f64) {
            let mut diag_bar = vec![0.0_f64; n_per + 1];
            for j in 0..=n_per {
                let s = (j as f64 * ln_phi / n_per as f64).exp();
                let win = make_win(ShapeKind::Sphere, h0 * s);
                let cs: Vec<Vec3> = shifts.iter().map(|c| c.scale(s)).collect();
                let res = par_map(&cs, nthreads, |&c| {
                    let pts = generate_d6_window(r_box, [s * scale_k; 3], c, &win, &steps);
                    let dec = build_dec_complex_seq(&pts, 4.00);
                    let nv = dec.pos.len() as f64;
                    let mut d = 0.0_f64;
                    for u in 0..dec.pos.len() { d += dec.diag_sum[u] / dec.vol[u]; }
                    d / nv
                });
                diag_bar[j] = res.iter().sum::<f64>() / res.len() as f64;
            }
            let end = (diag_bar[n_per] - diag_bar[0]).abs() / diag_bar[0].abs();
            let (m, a1, ph) = dft_amp_phase(&diag_bar[0..n_per]);
            println!("[G0-4] {}: w = {:.5}, <diag/vol> mean = {:.8e}, A1/mean = {:.4}%, phase = {:+.5}, endpoint = {:.2e}",
                     label, h0, m, 100.0 * a1, ph, end);
            (m, a1, ph)
        };
        let (_m1, a1_1, ph1) = run(W0, 1.0, "sphere w0 = 0.80000");
        let (_m2, a1_2, ph2) = run(w0p, k, "sphere w0' = phi^0.25 * w0");
        let amp_ratio = a1_2 / a1_1;
        let mut dph = ph2 - ph1;
        while dph > PI { dph -= 2.0 * PI; }
        while dph < -PI { dph += 2.0 * PI; }
        let expected = 2.0 * PI * 2.0 / 8.0; // 0.25 period = 2 samples of 8
        let ok = (amp_ratio - 1.0).abs() < 0.05 && (dph - expected).abs() < 0.35;
        println!("[G0-4] amplitude ratio = {:.5}, phase shift = {:+.5} (expected {:+.5}) -> {}",
                 amp_ratio, dph, expected, if ok { "PASS" } else { "CHECK" });
        println!();
    }

    // ---- four-shape showdown ----
    let shapes = shape_normals();
    let shifts = dsi_shifts_ball(m_ph, 1.2);
    for (name, kind) in shapes {
        let h_ref = match name {
            "RTC" => PHI / 2.0,
            _ => 1.0,
        };
        let v_ref = window_volume(&kind, h_ref);
        let h_unit = h_ref * (v_target / v_ref).powf(1.0 / 3.0);
        let v_check = window_volume(&kind, h_unit);
        let v_rel = (v_check - v_target).abs() / v_target;
        if name == "RTC" {
            println!("[Exp3A] RTC reference: h_ref = phi/2 = {:.6}, V_ref = {:.6}, 2 h_ref = {:.6}", h_ref, v_ref, 2.0 * h_ref);
        }
        println!("\n[Exp3A] === {} window: h_unit = {:.6}, V = {:.11e} (rel err {:.2e}) ===", name, h_unit, v_check, v_rel);
        assert!(v_rel < 1e-13, "{} volume normalisation failed", name);
        println!("[Exp3A]   j  eps/lnphi   V_win      <V>    2E/V   <diag/vol>   min_edge   <vol>");
        let mut diag_bar = vec![0.0_f64; n_per + 1];
        let mut coord_bar = vec![0.0_f64; n_per + 1];
        let mut v_bar = vec![0.0_f64; n_per + 1];
        let mut min_edge_lo = f64::INFINITY;
        let mut min_edge_hi = 0.0_f64;
        for j in 0..=n_per {
            let s = (j as f64 * ln_phi / n_per as f64).exp();
            let win = make_win(kind.clone(), s * h_unit);
            let v_win = window_volume(&kind, s * h_unit);
            let cs: Vec<Vec3> = shifts.iter().map(|c| c.scale(s)).collect();
            let res = par_map(&cs, nthreads, |&c| {
                let pts = generate_d6_window(r_box, [s, s, s], c, &win, &steps);
                let dec = build_dec_complex_seq(&pts, r_int);
                let nv = dec.pos.len();
                let ne = dec.edges.len();
                let mut diag = 0.0_f64;
                let mut vol_sum = 0.0_f64;
                for u in 0..nv { diag += dec.diag_sum[u] / dec.vol[u]; vol_sum += dec.vol[u]; }
                let mut minl = f64::INFINITY;
                for &(a, b) in &dec.edges {
                    let l = dec.pos[b].sub(dec.pos[a]).norm();
                    if l < minl { minl = l; }
                }
                (nv as f64, 2.0 * ne as f64 / nv as f64, diag / nv as f64, minl, vol_sum / nv as f64)
            });
            let m = m_ph as f64;
            let mut vv = 0.0; let mut cc = 0.0; let mut dd = 0.0; let mut mm = 0.0; let mut vs = 0.0;
            for &(a, b, d, e, f) in &res { vv += a; cc += b; dd += d; if e < mm || mm == 0.0 { mm = e; } vs += f; }
            v_bar[j] = vv / m;
            coord_bar[j] = cc / m;
            diag_bar[j] = dd / m;
            if mm < min_edge_lo { min_edge_lo = mm; }
            if mm > min_edge_hi { min_edge_hi = mm; }
            println!("[Exp3A] {:2}   {:6.3}   {:.5e}  {:6.1}  {:6.3}   {:+.6e}   {:.4e}   {:.5e}",
                     j, j as f64 / n_per as f64, v_win, vv / m, cc / m, dd / m, mm, vs / m);
        }
        let end_rel = (diag_bar[n_per] - diag_bar[0]).abs() / diag_bar[0].abs();
        let (dm, da1, dptp) = dft_a1_pub(&diag_bar[0..n_per]);
        let (cm, ca1, _) = dft_a1_pub(&coord_bar[0..n_per]);
        println!("[Exp3A] Summary {}: endpoint rel = {:.2e}, <V> mean = {:.1}, 2E/V mean = {:.4} (A1/mean {:.3}%), <diag/vol> mean = {:.6e} (A1/mean {:.4}%, ptp {:.4}%), min_edge in [{:.4e}, {:.4e}]",
                 name, end_rel, v_bar.iter().sum::<f64>() / (n_per + 1) as f64, cm, 100.0 * ca1, dm, 100.0 * da1, 100.0 * dptp, min_edge_lo, min_edge_hi);
    }
    println!("\n[Part B] COMPLETE ({:.1}s)", t0.elapsed().as_secs_f64());
}


fn g0_3_all81() {
    println!("=========================================================================");
    println!("Paper 6 R1 must-do 2: full 3^4 = 81 enumeration of the mod-3 residue classes");
    println!("=========================================================================\n");
    let roots = all_e8_roots();
    let mut passed = 0usize;
    let mut failed = 0usize;
    for k0 in 0..3i64 {
        for k1 in 0..3i64 {
            for k2 in 0..3i64 {
                for k3 in 0..3i64 {
                    let mut n00 = 0usize;
                    let mut n_glue = 0usize;
                    for r in &roots {
                        if let Some(y) = e8_apply_diag(r, k0, k1, k2, k3) {
                            if is_in_e8(&y) {
                                let c6 = coset_block(&r[0..6]);
                                let c2 = coset_block(&r[6..8]);
                                if c6 == 0 && c2 == 0 {
                                    n00 += 1;
                                } else {
                                    n_glue += 1;
                                }
                            }
                        }
                    }
                    let pass = n00 == 64 && n_glue == 176;
                    if pass { passed += 1; } else { failed += 1; }
                    println!("[G0-3-all81] ({},{},{},{}) -> (0,0) {}/64, glue {}/176, total {}/240 -> {}",
                             k0, k1, k2, k3, n00, n_glue, n00 + n_glue, if pass { "PASS" } else { "fail" });
                }
            }
        }
    }
    println!("[G0-3-all81] summary: {} PASS, {} fail (expected 3 PASS / 78 fail)", passed, failed);
    assert_eq!(passed, 3, "exactly three residue classes must pass");
    assert_eq!(failed, 78, "the other 78 classes must fail");
    println!("[G0-3-all81] PASS: only (0,0,0,0), (1,1,1,1), (2,2,2,2) stabilize all 240 roots");
}

fn main() {
    if std::env::args().any(|a| a == "--g0-3-all81") {
        g0_3_all81();
        return;
    }
    let t = Instant::now();
    println!("=========================================================================");
    println!("Paper 6 / Phase 12 Wave 1: Exp 2A [G0-3] + Exp 3A four-shape DSI showdown");
    println!("=========================================================================\n");
    run_part_a();
    run_part_b();
    println!("[Wave 1] COMPLETE, total wall time {:.1}s", t.elapsed().as_secs_f64());
}
