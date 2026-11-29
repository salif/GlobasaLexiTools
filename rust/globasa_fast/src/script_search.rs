//! Glyph assignment search for the Globasa print script (print_script/assign.py).
//!
//! Same cost and moves as assign.py's anneal_py (the reference and fallback):
//!   cost(a) = sum_{i<m} unit[i][a_i] + confusion * sum_{i,j} W[i][j] Q[a_i][a_j] / 2
//! Heat-bath steps: one symbol x, cost change for every candidate glyph (O(n K)), sample one at the
//! current temperature; banned: the blank (glyph 0), glyphs used by other symbols, glyphs `close` to
//! them. Q and close must be symmetric (checked): the step reads their rows contiguously. Every 4th step a swap of two symbols (Metropolis). Chains run in parallel (rayon); the random
//! numbers differ from numpy's, so results agree in cost, not bit for bit.
use numpy::PyReadonlyArray2;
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

struct Problem {
    n: usize,
    m: usize,
    k: usize,
    w: Vec<f32>,      // n x n
    q: Vec<f32>,      // k x k
    close: Vec<bool>, // k x k
    unit: Vec<f32>,   // m x k
    confusion: f64,
}

impl Problem {
    fn cost(&self, a: &[usize]) -> f64 {
        let mut c = 0.0f64;
        for i in 0..self.m {
            c += self.unit[i * self.k + a[i]] as f64;
        }
        let mut conf = 0.0f64;
        for i in 0..self.n {
            for j in 0..self.n {
                conf += (self.w[i * self.n + j] * self.q[a[i] * self.k + a[j]]) as f64;
            }
        }
        c + self.confusion * conf / 2.0
    }

    fn chain(&self, fixed: &[(usize, usize)], seed: u64, steps: usize, t0: f64, t1: f64) -> (f64, Vec<usize>) {
        let (n, m, k) = (self.n, self.m, self.k);
        let mut rng = Rng(seed);
        let mut a = vec![0usize; n];
        for &(i, g) in fixed {
            a[i] = g;
        }
        // random distinct start, glyph 0 (blank) excluded
        let mut perm: Vec<usize> = (1..k).collect();
        for i in 0..m {
            let j = i + rng.below(perm.len() - i);
            perm.swap(i, j);
            a[i] = perm[i];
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
                let wxy = self.w[x * n + y];
                base += wxy * self.q[gy * k + cur];
                let qrow = &self.q[gy * k..(gy + 1) * k];
                let crow = &self.close[gy * k..(gy + 1) * k];
                for ((s, &qv), (b, &cv)) in acc.iter_mut().zip(qrow).zip(bad.iter_mut().zip(crow)) {
                    *s += wxy * qv;
                    *b |= cv;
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
                let d = self.cost(&a) - before;
                if !(d < 0.0 || rng.unit() < (-d / temp).exp()) {
                    a.swap(i, j);
                }
            }
        }
        (self.cost(&a), a)
    }
}

fn problem(w: &PyReadonlyArray2<f32>, q: &PyReadonlyArray2<f32>, close: Option<&PyReadonlyArray2<bool>>,
           unit: &PyReadonlyArray2<f32>, confusion: f64) -> PyResult<Problem> {
    let (wv, qv, uv) = (w.as_array(), q.as_array(), unit.as_array());
    let (n, k, m) = (wv.shape()[0], qv.shape()[0], uv.shape()[0]);
    if wv.shape()[1] != n || qv.shape()[1] != k || uv.shape()[1] != k || m > n {
        return Err(pyo3::exceptions::PyValueError::new_err("inconsistent array shapes"));
    }
    let p = Problem {
        n,
        m,
        k,
        w: wv.iter().cloned().collect(),
        q: qv.iter().cloned().collect(),
        close: match close {
            Some(c) => c.as_array().iter().cloned().collect(),
            None => vec![false; k * k],
        },
        unit: uv.iter().cloned().collect(),
        confusion,
    };
    // the search reads rows a_y of Q and close in place of columns: both must be symmetric
    for i in 0..k {
        for j in (i + 1)..k {
            if (p.q[i * k + j] - p.q[j * k + i]).abs() > 1e-6 * (1.0 + p.q[i * k + j].abs())
                || p.close[i * k + j] != p.close[j * k + i] {
                return Err(pyo3::exceptions::PyValueError::new_err("Q and close must be symmetric"));
            }
        }
    }
    Ok(p)
}

/// Cost of one assignment (same formula as assign.py's cost()).
#[pyfunction]
pub fn slot_cost(w: PyReadonlyArray2<f32>, q: PyReadonlyArray2<f32>, unit: PyReadonlyArray2<f32>,
                 a: Vec<usize>, confusion: f64) -> PyResult<f64> {
    Ok(problem(&w, &q, None, &unit, confusion)?.cost(&a))
}

/// `restarts` annealing chains in parallel; returns [(cost, assignment)], one per chain.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn anneal_slot(py: Python<'_>, w: PyReadonlyArray2<f32>, q: PyReadonlyArray2<f32>,
                   close: PyReadonlyArray2<bool>, unit: PyReadonlyArray2<f32>, fixed: Vec<Vec<usize>>,
                   seed: u64, restarts: usize, steps: usize, confusion: f64, t0: f64, t1: f64)
                   -> PyResult<Vec<(f64, Vec<usize>)>> {
    let p = problem(&w, &q, Some(&close), &unit, confusion)?;
    let fixed: Vec<(usize, usize)> = fixed.iter().map(|v| (v[0], v[1])).collect();
    Ok(py.allow_threads(|| {
        (0..restarts as u64)
            .into_par_iter()
            .map(|r| p.chain(&fixed, seed.wrapping_add(r).wrapping_mul(0x2545F4914F6CDD1D), steps, t0, t1))
            .collect()
    }))
}
