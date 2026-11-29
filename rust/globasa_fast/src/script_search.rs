//! Glyph assignment search for the Globasa print script (print_script/assign.py, assign_rules.py).
//!
//! Same cost and moves as print_script/search.py (the reference and fallback):
//!   cost(a) = sum_{i<m} unit[i][a_i] + confusion * sum_t sum_{i,j} W[t][i][j] Q[t][a_i][a_j] / 2
//! T terms: one per slot whose forms follow from this assignment (T = 1 for a single slot).
//! Heat-bath steps: one symbol x, cost change for every candidate glyph (O(n K)), sample one at the
//! current temperature; banned: the blank (glyph 0), glyphs used by other symbols, glyphs `close` to
//! them, and glyphs with an infinite unit cost (not usable for that symbol). Each Q[t] and close must
//! be symmetric (checked): the step reads their rows contiguously. Every 4th step a swap of two
//! symbols (Metropolis). Chains run in parallel (rayon); the random numbers differ from numpy's, so
//! results agree in cost, not bit for bit.
use numpy::{PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The tables are BORROWED from the numpy arrays (zero copy: copying the K x K tables helped
/// exhaust RAM on 2026-11-29); the arrays must be C-contiguous and outlive the search.
struct Problem<'a> {
    t: usize,
    n: usize,
    m: usize,
    k: usize,
    w: &'a [f32],      // t x n x n
    q: &'a [f32],      // t x k x k
    close: &'a [bool], // k x k (empty: no bans, cost evaluation only)
    ts: usize,         // strict terms (0 = none)
    strict: &'a [bool],       // ts x n x n: symbol pairs under a hard distinctness constraint
    close_strict: &'a [bool], // ts x k x k: glyph pairs too alike for them
    unit: &'a [f32],   // m x k
    confusion: f64,
}

impl Problem<'_> {
    fn cost(&self, a: &[usize]) -> f64 {
        let mut c = 0.0f64;
        for i in 0..self.m {
            c += self.unit[i * self.k + a[i]] as f64;
        }
        let (n, k) = (self.n, self.k);
        let mut conf = 0.0f64;
        for t in 0..self.t {
            let (w, q) = (&self.w[t * n * n..], &self.q[t * k * k..]);
            for i in 0..n {
                for j in 0..n {
                    conf += (w[i * n + j] * q[a[i] * k + a[j]]) as f64;
                }
            }
        }
        c + self.confusion * conf / 2.0
    }

    /// Hard constraints of symbol i against all others (distinct, not close, strict pairs apart).
    fn ok_at(&self, a: &[usize], i: usize) -> bool {
        let (n, k) = (self.n, self.k);
        (0..n).filter(|&y| y != i).all(|y| {
            a[y] != a[i]
                && !self.close[a[i] * k + a[y]]
                && (0..self.ts).all(|t| !(self.strict[t * n * n + i * n + y]
                    && self.close_strict[t * k * k + a[i] * k + a[y]]))
        })
    }

    fn chain(&self, fixed: &[(usize, usize)], seed: u64, steps: usize, t0: f64, t1: f64) -> (f64, Vec<usize>) {
        let (n, m, k) = (self.n, self.m, self.k);
        let mut rng = Rng(seed);
        let mut a = vec![0usize; n];
        for &(i, g) in fixed {
            a[i] = g;
        }
        // random distinct start among each symbol's usable glyphs (finite unit cost), blank excluded
        let mut used = vec![false; k];
        used[0] = true;
        for &(_, g) in fixed {
            used[g] = true;
        }
        for i in 0..m {
            let free: Vec<usize> = (1..k)
                .filter(|&g| !used[g] && self.unit[i * k + g].is_finite())
                .collect();
            let g = if free.is_empty() { (1..k).find(|&g| !used[g]).unwrap_or(1) } else { free[rng.below(free.len())] };
            a[i] = g;
            used[g] = true;
        }
        let mut delta = vec![0f64; k];
        let mut bad = vec![false; k];
        let mut acc = vec![0f32; k];
        let mut scale: Option<f64> = None;
        for step in 0..steps {
            let x = rng.below(m);
            let cur = a[x];
            // Q and close are symmetric, so row a_y of each is read contiguously (cache- and
            // SIMD-friendly) instead of striding down column a_y for every candidate g.
            bad.iter_mut().for_each(|b| *b = false);
            bad[0] = true;
            acc.iter_mut().for_each(|v| *v = 0.0);
            let mut base = 0.0f32;
            for y in 0..n {
                if y == x {
                    continue;
                }
                let gy = a[y];
                bad[gy] = true;
                let crow = &self.close[gy * k..(gy + 1) * k];
                for (b, &cv) in bad.iter_mut().zip(crow) {
                    *b |= cv;
                }
                for t in 0..self.ts {
                    if self.strict[t * n * n + x * n + y] {
                        let srow = &self.close_strict[t * k * k + gy * k..t * k * k + (gy + 1) * k];
                        for (b, &cv) in bad.iter_mut().zip(srow) {
                            *b |= cv;
                        }
                    }
                }
                for t in 0..self.t {
                    let wxy = self.w[t * n * n + x * n + y];
                    if wxy == 0.0 {
                        continue;
                    }
                    let q = &self.q[t * k * k..(t + 1) * k * k];
                    base += wxy * q[gy * k + cur];
                    for (s, &qv) in acc.iter_mut().zip(&q[gy * k..(gy + 1) * k]) {
                        *s += wxy * qv;
                    }
                }
            }
            let urow = &self.unit[x * k..(x + 1) * k];
            let ucur = urow[cur];
            for g in 0..k {
                delta[g] = if bad[g] {
                    f64::INFINITY
                } else {
                    (urow[g] - ucur) as f64 + self.confusion * (acc[g] - base) as f64
                };
            }
            let finite: Vec<f64> = delta.iter().cloned().filter(|d| d.is_finite()).collect();
            if finite.is_empty() {
                continue;
            }
            let sc = *scale.get_or_insert_with(|| {
                let mut v: Vec<f64> = finite.iter().map(|d| d.abs()).collect();
                v.sort_by(|p, q| p.partial_cmp(q).unwrap());
                let med = v[v.len() / 2];
                if med > 0.0 { med } else { 1.0 }
            });
            let temp = sc * t0 * (t1 / t0).powf(step as f64 / steps as f64);
            let dmin = finite.iter().cloned().fold(f64::INFINITY, f64::min);
            let mut total = 0.0f64;
            for d in delta.iter_mut() {
                *d = if d.is_finite() { (-(*d - dmin) / temp).exp() } else { 0.0 };
                total += *d;
            }
            let mut r = rng.unit() * total;
            let mut pick = cur;
            for (g, &p) in delta.iter().enumerate() {
                if p > 0.0 {
                    pick = g;
                    if r < p {
                        break;
                    }
                    r -= p;
                }
            }
            a[x] = pick;
            if step % 4 == 3 && m > 1 {
                let i = rng.below(m);
                let mut j = rng.below(m - 1);
                if j >= i {
                    j += 1;
                }
                let before = self.cost(&a);
                a.swap(i, j);
                let d = if self.ok_at(&a, i) && self.ok_at(&a, j) { self.cost(&a) - before } else { f64::INFINITY };
                if !(d < 0.0 || rng.unit() < (-d / temp).exp()) {
                    a.swap(i, j);
                }
            }
        }
        (self.cost(&a), a)
    }
}

fn contiguous<'a, T: numpy::Element, D: numpy::ndarray::Dimension>(x: &'a numpy::PyReadonlyArray<'_, T, D>, what: &str)
    -> PyResult<&'a [T]> {
    x.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err(
        format!("{what} must be C-contiguous (np.ascontiguousarray)")))
}

#[allow(clippy::too_many_arguments)]
fn problem<'a>(w: &'a PyReadonlyArray3<'_, f32>, q: &'a PyReadonlyArray3<'_, f32>,
               close: Option<&'a PyReadonlyArray2<'_, bool>>, unit: &'a PyReadonlyArray2<'_, f32>,
               confusion: f64, strict: Option<&'a PyReadonlyArray3<'_, bool>>,
               close_strict: Option<&'a PyReadonlyArray3<'_, bool>>) -> PyResult<Problem<'a>> {
    let (ws, qs, us) = (w.shape(), q.shape(), unit.shape());
    let (t, n, k, m) = (ws[0], ws[1], qs[1], us[0]);
    if qs[0] != t || ws[2] != n || qs[2] != k || us[1] != k || m > n {
        return Err(pyo3::exceptions::PyValueError::new_err("inconsistent array shapes"));
    }
    let close_s: &[bool] = match close {
        Some(c) => {
            if c.shape() != [k, k] {
                return Err(pyo3::exceptions::PyValueError::new_err("close must be K x K"));
            }
            contiguous(c, "close")?
        }
        None => &[],
    };
    let mut p = Problem {
        t,
        n,
        m,
        k,
        w: contiguous(w, "W")?,
        q: contiguous(q, "Q")?,
        close: close_s,
        unit: contiguous(unit, "unit")?,
        confusion,
        ts: 0,
        strict: &[],
        close_strict: &[],
    };
    if let (Some(s), Some(c)) = (strict, close_strict) {
        let (ss, cs) = (s.shape(), c.shape());
        if ss[1] != n || ss[2] != n || cs[0] != ss[0] || cs[1] != k
            || cs[2] != k {
            return Err(pyo3::exceptions::PyValueError::new_err("inconsistent strict shapes"));
        }
        p.ts = ss[0];
        p.strict = contiguous(s, "strict")?;
        p.close_strict = contiguous(c, "close_strict")?;
    }
    // the search reads rows a_y of Q and close in place of columns: both must be symmetric
    for i in 0..k {
        for j in (i + 1)..k {
            let asym = (0..t).any(|s| {
                let (a, b) = (p.q[s * k * k + i * k + j], p.q[s * k * k + j * k + i]);
                (a - b).abs() > 1e-6 * (1.0 + a.abs())
            });
            let sasym = (0..p.ts).any(|s| p.close_strict[s * k * k + i * k + j] != p.close_strict[s * k * k + j * k + i]);
            let casym = !p.close.is_empty() && p.close[i * k + j] != p.close[j * k + i];
            if asym || sasym || casym {
                return Err(pyo3::exceptions::PyValueError::new_err("Q and close must be symmetric"));
            }
        }
    }
    Ok(p)
}

/// Cost of one assignment (same formula as print_script/search.py's cost()); W (T, n, n), Q (T, K, K).
#[pyfunction]
pub fn slot_cost(w: PyReadonlyArray3<f32>, q: PyReadonlyArray3<f32>, unit: PyReadonlyArray2<f32>,
                 a: Vec<usize>, confusion: f64) -> PyResult<f64> {
    Ok(problem(&w, &q, None, &unit, confusion, None, None)?.cost(&a))
}

/// `restarts` annealing chains in parallel; returns [(cost, assignment)], one per chain.
/// strict (T, n, n) / close_strict (T, K, K): optional hard pair constraints (search.py's arguments).
#[pyfunction]
#[pyo3(signature = (w, q, close, unit, fixed, seed, restarts, steps, confusion, t0, t1, strict=None, close_strict=None))]
#[allow(clippy::too_many_arguments)]
pub fn anneal_slot(py: Python<'_>, w: PyReadonlyArray3<f32>, q: PyReadonlyArray3<f32>,
                   close: PyReadonlyArray2<bool>, unit: PyReadonlyArray2<f32>, fixed: Vec<Vec<usize>>,
                   seed: u64, restarts: usize, steps: usize, confusion: f64, t0: f64, t1: f64,
                   strict: Option<PyReadonlyArray3<bool>>, close_strict: Option<PyReadonlyArray3<bool>>)
                   -> PyResult<Vec<(f64, Vec<usize>)>> {
    let p = problem(&w, &q, Some(&close), &unit, confusion, strict.as_ref(), close_strict.as_ref())?;
    let fixed: Vec<(usize, usize)> = fixed.iter().map(|v| (v[0], v[1])).collect();
    Ok(py.allow_threads(|| {
        (0..restarts as u64)
            .into_par_iter()
            .map(|r| p.chain(&fixed, seed.wrapping_add(r).wrapping_mul(0x2545F4914F6CDD1D), steps, t0, t1))
            .collect()
    }))
}
