extern crate nalgebra as na;
use std::cmp::{self, Ordering};
use std::collections::HashMap;

type Pt = na::Vector3<f64>;
type Pt2 = na::Matrix3<f64>;

/// Возвращает знак числа.
///
/// # Arguments
/// * `a` - Число, для которого нужно определить знак.
///
/// # Returns
/// * `-1.0` если число меньше 0.0.
/// * `0.0` если число равно 0.0.
/// * `1.0` если число больше 0.0.
/// * `f64::NAN` если число не является числом.
fn sign(a: f64) -> f64 {
    match std::cmp::PartialOrd::partial_cmp(&a, &0.0) {
        Some(Ordering::Less) => -1.0,
        Some(Ordering::Equal) => 0.0,
        Some(Ordering::Greater) => 1.0,
        None => f64::NAN,
    }
}

/// Вычисляет расстояние между двумя точками, а также их производные.
///
/// # Arguments
/// * `a` - Первая точка.
/// * `b` - Вторая точка.
///
/// # Returns
/// * Кортеж `(f, f1, f11)`, где:
///   - `f` - расстояние между точками.
///   - `f1` - производная расстояния по координатам.
///   - `f11` - вторая производная расстояния по координатам.
fn dist(a: Pt, b: Pt) -> (f64, Pt, Pt2) {
    const EPS1: f64 = 1e-15;
    const EPS2: f64 = 1e-8;

    let mut t = b - a;

    for i in 0..3 {
        if t[i].abs() < EPS1 {
            t[i] = EPS2;
        } else if t[i].abs() < EPS2 {
            t[i] = sign(t[i]) * EPS2;
        }
    }

    let f = t.norm();

    let f1 = t / f;

    let f11 = na::Matrix3::from_fn(|i, j| {
        (if i == j { 1.0 / f } else { 0.0 }) - (t[i] * t[j]) / f.powi(3)
    });

    (f, f1, f11)
}

/// Вычисляет композицию функций и их производные.
///
/// # Arguments
/// * `f` - Кортеж `(f, f1, f2)`, представляющий функцию и её производные.
/// * `g` - Кортеж `(g, g1, g2)`, представляющий другую функцию и её производные.
///
/// # Returns
/// * Кортеж `(y, y1, y11)`, где:
///   - `y` - значение композиции функций.
///   - `y1` - первая производная композиции.
///   - `y11` - вторая производная композиции.
fn comp_diff(f: (f64, f64, f64), g: (f64, Pt, Pt2)) -> (f64, Pt, Pt2) {
    let y = f.0;
    let y1 = g.1 * f.1;

    let y11 = na::Matrix3::from_fn(|i, j| {
        (if i == j { f.1 * g.2[(i, i)] } else { 0.0 }) + (g.1[i] * g.1[j]) * f.2
    });

    (y, y1, y11)
}

/// Вычисляет экспоненциальную функцию и её производные.
///
/// # Arguments
/// * `n` - Параметр n.
/// * `b` - Параметр b.
/// * `r` - Расстояние.
///
/// # Returns
/// * Кортеж `(w, w1, w11)`, где:
///   - `w` - значение экспоненциальной функции.
///   - `w1` - первая производная экспоненциальной функции.
///   - `w11` - вторая производная экспоненциальной функции.
fn pexp(n: f64, b: f64, r: f64) -> (f64, f64, f64) {
    const EPS: f64 = -30.0;

    let a = n / (4.0 * std::f64::consts::PI);

    let ab = a * b;

    const R_K: f64 = 300.0;

    let emul = -R_K;
    let einner = emul * r;
    let (w, w1, w11) = if /*einner >= EPS*/ false {
        let t = einner.exp();
        let t1 = emul * t;
        let t11 = emul * t1;
        (t, t1, t11)
    } else {
        (0.0, 0.0, 0.0)
    };

    let emul = -b;
    let einner = emul * r;
    let (ebr, ebr1, ebr11) = if einner >= EPS {
        let t = ab * einner.exp();
        let t1 = emul * t;
        let t11 = emul * t1;
        (t, t1, t11)
    } else {
        (0.0, 0.0, 0.0)
    };

    if w == 0.0 {
        return (ebr, ebr1, ebr11);
    }

    let eb2r = (-(b * r).powi(2)).exp();
    let eb2r1 = -2.0 * b * r * eb2r;
    let eb2r11 = -2.0 * b * eb2r + 4.0 * b.powi(2) * r.powi(2) * eb2r;

    let t = eb2r * ab - ebr;
    let t1 = eb2r1 * ab - ebr1;
    let t11 = eb2r11 * ab - ebr11;

    (
        (ebr + w * t),
        (ebr1 + w1 * t + w * t1),
        (ebr11 + w11 * t + 2.0 * w1 * t1 + w * t11),
    )
}

/// Вычисляет экспоненциальную функцию для заданных параметров и точек.
///
/// # Arguments
/// * `params` - Кортеж `(n, b)`, представляющий параметры.
/// * `x0` - Первая точка.
/// * `x` - Вторая точка.
///
/// # Returns
/// * Кортеж `(y, y1, y11)`, где:
///   - `y` - значение экспоненциальной функции.
///   - `y1` - первая производная экспоненциальной функции.
///   - `y11` - вторая производная экспоненциальной функции.
fn aexp((n, b): (f64, f64), x0: Pt, x: Pt) -> (f64, Pt, Pt2) {
    let r = dist(x0, x);
    let p = pexp(n, b, r.0);

    comp_diff(p, r)
}


/// Складывает два кортежа, представляющих значения и их производные.
///
/// # Arguments
/// * `a` - Первый кортеж `(f, f1, f2)`.
/// * `b` - Второй кортеж `(g, g1, g2)`.
///
/// # Returns
/// * Кортеж `(y, y1, y11)`, где:
///   - `y` - сумма значений.
///   - `y1` - сумма первых производных.
///   - `y11` - сумма вторых производных.
fn pt_add(a: (f64, Pt, Pt2), b: (f64, Pt, Pt2)) -> (f64, Pt, Pt2) {
    (a.0 + b.0, a.1 + b.1, a.2 + b.2)
}


/// Вычисляет сумму экспоненциальных функций для заданных координат и параметров.
///
/// # Arguments
/// * `coords` - Срез массива точек.
/// * `params` - Срез массива параметров.
/// * `x` - Точка, для которой нужно вычислить функцию.
///
/// # Returns
/// * Кортеж `(y, y1, y11)`, где:
///   - `y` - сумма значений экспоненциальных функций.
///   - `y1` - сумма первых производных.
///   - `y11` - сумма вторых производных.
///
/// # Panics
/// * Если длины `coords` и `params` не совпадают.
pub fn ed(coords: &[Pt], params: &[(f64, f64)], x: Pt) -> (f64, Pt, Pt2) {
    let mut r = (0.0, na::Vector3::zeros(), na::Matrix3::zeros());

    assert!(coords.len() == params.len());

    for i in 0..coords.len() {
        let eda = aexp(params[i], coords[i], x);
        r = pt_add(r, eda);
    }

    r
}

/// Выполняет одномерный метод Ньютона для нахождения корня функции.
///
/// # Arguments
/// * `f` - Функция, возвращающая значение функции, её первую и вторую производные.
/// * `x0` - Начальное приближение корня.
///
/// # Returns
/// * `Some(x)` - Найденное значение корня, если метод сходится.
/// * `None` - Если метод не сходится или возникает ошибка.
fn newton_1d(f: impl Fn(f64) -> (f64, f64, f64), mut x0: f64) -> Option<f64> {
    let mut y = f(x0);
    let mut j = 0;

    while j < 5 {
        let h1 = 1.0 / y.2;
        if h1 > 1e6 {
            return None;
        }
        x0 -= h1 * y.1;
        y = f(x0);

        j += 1;

        if y.0 < 1e-6 {
            return None;
        }

        if y.1 < 1e-9 {
            return Some(x0);
        }
    }

    Some(x0)
}


/// Выполняет метод Ньютона для нахождения корня многомерной функции.
///
/// # Arguments
/// * `f` - Функция, возвращающая значение функции, её градиент и гессиан.
/// * `x0` - Начальное приближение корня.
///
/// # Returns
/// * `Some((x, y))` - Найденное значение корня и значения функции, градиента и гессиана в этой точке, если метод сходится.
/// * `None` - Если метод не сходится или возникает ошибка.
fn newton(f: impl Fn(Pt) -> (f64, Pt, Pt2), mut x0: Pt) -> Option<(Pt, (f64, Pt, Pt2))> {
    let mut y = f(x0);
    let mut j = 0;

    while j < 100 {
        let h1 = y.2.try_inverse()?;
        if h1.determinant() > 1e9 {
            return None;
        }

        let rv = h1 * y.1;
        if rv.norm() > 0.5 {
            return None;
        }

        let rvn = rv / rv.norm();
        let k = newton_1d(
            |x| {
                let t = f(x0 + rv * x);
                (
                    t.0,
                    t.1.dot(&rvn),
                    *(rvn.transpose() * t.2 * rvn).as_scalar(),
                )
            },
            -0.5,
        )?;

        x0 += k * rv;
        y = f(x0);
        j += 1;

        if y.0 < 1e-6 {
            return None;
        }

        if y.1.norm() < 1e-9 {
            return Some((x0, y));
        }
    }

    if y.1.norm() > 1e-5 {
        return None;
    }

    Some((x0, y))
}

#[derive(Debug, Clone)]
struct Cp {
    order: i8,
    x: Pt,
    y: (f64, Pt, Pt2),
    eig: [(f64, Pt); 3],
}

fn find_cp_par(coords: &[Pt], params: &[(f64, f64)], x: Pt) -> Option<Cp> {
    let cp_cand = newton(|x| ed(coords, params, x), x)?;

    let eig = {
        let t = na::SymmetricEigen::new(cp_cand.1 .2);
        let evals = t.eigenvalues.iter().copied();
        let evecs = (0..3).map(|i| t.eigenvectors.row(i).clone_owned().transpose());

        let mut t = evals.zip(evecs);

        let mut t = [t.next().unwrap(), t.next().unwrap(), t.next().unwrap()];
        t.sort_by(|a, b| cmp::PartialOrd::partial_cmp(&a.0, &b.0).unwrap());
        t
    };

    let order = eig.iter().map(|x| sign(x.0) as i8).sum::<i8>();

    Some(Cp {
        order,
        x: cp_cand.0,
        y: cp_cand.1,
        eig,
    })
}


fn find_cp_iter_fn(coords: &[Pt]) -> impl Iterator<Item = Pt> + use<'_> {
    use genawaiter::sync::Gen;

    Gen::new(|co| async move{
        for i in 0..coords.len() {
            co.yield_(coords[i]).await;
            for j in (i + 1)..coords.len() {
                if (coords[i] - coords[j]).norm() > 8.0 {
                    continue;
                }
                co.yield_((coords[i] + coords[j]) / 2.0).await;
                for k in (j + 1)..coords.len() {
                    if (coords[i] - coords[k]).norm() > 8.0 || (coords[j] - coords[k]).norm() > 8.0 {
                        continue;
                    }
                    co.yield_((coords[i] + coords[j] + coords[k]) / 3.0).await;
                    for l in (k + 1)..coords.len() {
                        if (coords[i] - coords[l]).norm() > 8.0
                            || (coords[j] - coords[l]).norm() > 8.0
                            || (coords[k] - coords[l]).norm() > 8.0
                            {
                                continue;
                            }

                            co.yield_((coords[i] + coords[j] + coords[k] + coords[l]) / 4.0).await;
                    }
                }
            }
        }
    }).into_iter()
}

fn find_cps_rayon_bridge(coords: &[Pt], params: &[(f64, f64)]) -> Vec<Cp> {
    use rayon::prelude::*;
    use rayon::iter::ParallelBridge;

    find_cp_iter_fn(coords)
        .par_bridge()
        .filter_map(|x| find_cp_par(coords, params, x))
        .fold(Vec::new, |mut res: Vec<Cp>, pt: Cp| {
            let mut f = true;
            for cp in res.iter() {
                if cp.order == pt.order && (cp.x - pt.x).norm() < 0.02 {
                    f = false;
                    break;
                }
            }
            if f {
                res.push(pt);
            }
            res
        })
        .reduce(Vec::new, |a, b| {
            let mut res: Vec<Cp> = Vec::new();
            for pt in a.into_iter().chain(b.into_iter()) {
                let mut f = true;
                for cp in res.iter() {
                    if cp.order == pt.order && (cp.x - pt.x).norm() < 0.02 {
                        f = false;
                        break;
                    }
                }
                if f {
                    res.push(pt);
                }
            }
            res
        })
}

fn read_xyz(filename: impl AsRef<std::path::Path>) -> Option<(Vec<String>, Vec<Pt>)> {
    use std::fs::File;
    use std::io::{BufRead, BufReader};

    let f = BufReader::new(File::open(filename).ok()?);

    let mut lines = f.lines();

    let n: usize = lines.next()?.ok()?.trim().parse::<usize>().ok()?;

    let _comment = lines.next()?.ok()?;

    let mut atoms = Vec::new();
    let mut coords = Vec::new();

    for _i in 0..n {
        let line = lines.next()?.ok()?;
        let mut line = line.split_whitespace().filter(|x| !x.is_empty());

        atoms.push(line.next()?.to_string());
        coords.push(na::Vector3::<f64>::new(
            line.next()?.parse::<f64>().ok()?,
            line.next()?.parse::<f64>().ok()?,
            line.next()?.parse::<f64>().ok()?,
        ));
    }

    Some((atoms, coords))
}

fn apply_params(atoms: &[String], params: &HashMap<String, (f64, f64)>) -> Vec<(f64, f64)> {
    atoms.iter().map(|x| params[x]).collect::<Vec<_>>()
}

fn ascent(f: impl Fn(Pt) -> (f64, Pt, Pt2), mut x0: Pt) -> Vec<Pt> {
    let mut y = f(x0);
    let mut y0 = 0.0;
    let mut res = Vec::new();
    let mut j = 0;
    while y0 < y.0 && j < 100 {
        x0 += y.1 / y.1.norm() * 0.02;
        y0 = y.0;
        y = f(x0);
        res.push(x0);
        j += 1;
    }

    res
}

struct CpPath {
    track: Vec<Pt>,
    imean: usize,
    iends: (usize, usize),
}

fn find_nucleus(cps: &[Cp], x0: Pt) -> usize {
    cps.iter()
        .enumerate()
        .filter(|(_i, cp)| cp.order == -3)
        .map(|(i, cp)| (i, (cp.x - x0).norm()))
        .fold((usize::MAX, f64::INFINITY), |best, (i, d)| {
            if d < best.1 {
                (i, d)
            } else {
                best
            }
        })
        .0
}

fn gen_path(coords: &[Pt], params: &[(f64, f64)], cps: &[Cp], i: usize) -> Option<CpPath> {
    if cps[i].order != -1 {
        return None;
    }

    let evec = cps[i].eig[2].1;

    let half_path1 = ascent(|x| ed(coords, params, x), cps[i].x - evec * 0.02);
    let half_path2 = ascent(|x| ed(coords, params, x), cps[i].x + evec * 0.02);

    let res = half_path1
        .into_iter()
        .step_by(2)
        .rev()
        .chain(Some(cps[i].x))
        .chain(half_path2.into_iter().step_by(2))
        .collect::<Vec<_>>();

    let ends = (
        find_nucleus(cps, res[0]),
        find_nucleus(cps, res[res.len() - 1]),
    );

    Some(CpPath {
        track: res,
        imean: i,
        iends: ends,
    })
}

fn main() {
    let params = {
        let mut t = HashMap::new();
        t.insert("H".to_string(), (1.0, 3.681));
        t.insert("B".to_string(), (5.0, 3.713));
        t.insert("C".to_string(), (6.0, 3.967));
        t.insert("N".to_string(), (7.0, 4.306));
        t.insert("O".to_string(), (8.0, 4.530));
        t.insert("F".to_string(), (9.0, 5.046));
        t.insert("P".to_string(), (15.0, 4.103));
        t.insert("S".to_string(), (16.0, 4.217));
        t.insert("Cl".to_string(), (17.0, 4.286));
        t
    };

    let mut args_os = std::env::args_os();

    if args_os.len() != 2 {
        eprintln!("Usage: ./eds_cp <xyz file>");
        return;
    }

    let filename = args_os.nth(1).unwrap();

    let (atoms, coords) = read_xyz(filename).unwrap();

    let params = apply_params(&atoms, &params);

    let cps = find_cps_rayon_bridge(&coords, &params);

    let mut paths = Vec::new();
    for i in 0..cps.len() {
        if let Some(pth) = gen_path(&coords, &params, &cps, i) {
            paths.push(pth);
        }
    }

    println!("import numpy as np");
    println!("");

    println!("##### NUCLEI #####\n");

    println!("nucs_coord = np.array([");
    for nuc in &coords {
        println!("    [{:8.4}, {:8.4}, {:8.4}],", nuc[0], nuc[1], nuc[2]);
    }
    println!("])");

    print!("nucs_lbl = [");
    for lbl in &atoms {
        print!("'{}', ", lbl);
    }
    println!("]");

    println!("##### CPS #####\n");

    print!("cps_order = np.array([");
    for cp in cps.iter() {
        print!("{:+}, ", cp.order);
    }
    println!("])\n");

    println!("cps_coord = np.array([");
    for cp in cps.iter() {
        println!("    [{:8.4}, {:8.4}, {:8.4}],", cp.x[0], cp.x[1], cp.x[2]);
    }
    println!("])\n");

    print!("cps_prop = [");
    for cp in &cps {
        println!("    {{");

        println!("        'density': {:8.5},", cp.y.0);
        println!("        'gradnorm': {:.3e},", cp.y.1.norm());
        println!("        'laplacian': {:8.5},", cp.y.2.trace());
        println!("        'eigval1': {:8.5},", cp.eig[0].0);
        println!("        'eigval2': {:8.5},", cp.eig[1].0);
        println!("        'eigval3': {:8.5},", cp.eig[2].0);

        println!("    }},");
    }
    println!("]\n");

    println!("##### PATHS #####\n");

    println!("paths_coord = [");
    for pth in &paths {
        println!("    np.array([");
        for pt in &pth.track {
            println!("        [{:8.4}, {:8.4}, {:8.4}],", pt[0], pt[1], pt[2]);
        }
        println!("    ]),");
    }
    println!("]");
    println!();

    println!("paths_strengh = np.array([");
    for pth in &paths {
        print!("{:8.4}, ", cps[pth.imean].y.0);
    }
    println!("])");
    println!();

    println!("##### VISUALIZATION #####\n");
    let s = include_str!("draw_base.pyh");

    println!("{}", s);
}
