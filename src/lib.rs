//use rayon::prelude::*;
use log::{debug, info, trace, warn};
use thiserror::Error;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    fn randvec(count: usize) -> Vec<Vec<f64>> {
        let mut rng = rand::rng();
        (0..count)
            .map(|i| vec![i as f64 / count as f64, rng.random()])
            .collect()
    }

    #[test]
    fn multiple_len() {
        let _ = env_logger::try_init();
        let v = randvec(80);
        for count in [2, 3, 40, v.len() - 1, v.len()] {
            assert_eq!(simplify_coords_brute(&v, count).unwrap().len(), count);
        }
    }

    #[test]
    fn performance() {
        let _ = env_logger::try_init();
        let v = randvec(5000);
        assert_eq!(simplify_coords_brute(&v, 40).unwrap().len(), 40);
    }
}

#[derive(Error, Debug)]
pub enum SimplifyError {
    #[error("Cannot represent {n} items using mask {mask}")]
    TooLargeInput { n: usize, mask: u64 },
    #[error("Cannot simplify {n} items into {count}")]
    InvalidCount { n: usize, count: usize },
}

pub fn simplify_coords_brute(
    input: &Vec<Vec<f64>>,
    count: usize,
) -> Result<Vec<Vec<f64>>, SimplifyError> {
    let n = input.len();
    let mask: u64 = 0xffff;
    if n > mask as usize {
        return Err(SimplifyError::TooLargeInput { n, mask });
    }
    if count > n || count < 2 {
        return Err(SimplifyError::InvalidCount { n, count });
    }
    if count == 2 {
        return Ok(vec![input[0].clone(), input[input.len() - 1].clone()]);
    }

    // pairwise cost, only includes backwards edges (row > col)
    let mut pairback = vec![vec![f64::INFINITY; n]; n];
    // cost to get from node 0 to col with row midpoints
    let mut costs = vec![vec![f64::INFINITY; n]; count - 1];

    info!("preprocess start");
    //pairback.par_iter_mut().enumerate().for_each(|(end_i, pairback_end)| {
    pairback
        .iter_mut()
        .enumerate()
        .for_each(|(end_i, pairback_end)| {
            let end = &input[end_i];
            debug!("{end_i}/{n}");
            for (start_i, start) in input[..end_i].iter().enumerate() {
                let mut cost = 0.0f64;
                let coeff = (end[1] - start[1]) / (end[0] - start[0]);
                for mid in input[start_i + 1..end_i].iter() {
                    let v = start[1] + coeff * (mid[0] - start[0]) - mid[1];
                    cost += v * v;
                }
                pairback_end[start_i] = cost;
            }
        });
    for (end_i, end) in costs[0].iter_mut().enumerate() {
        *end = pairback[end_i][0];
    }

    info!("preprocess done");

    for ninter in 1..=(count - 2) {
        debug!("{ninter}/{}", count - 2);
        for end in ninter+1..n {
            let mut best = f64::INFINITY;
            for mid in ninter..end {
                let mut cost = costs[ninter - 1][mid] + pairback[end][mid];
                cost = f64::from_bits((cost.to_bits() & (!mask)) | mid as u64);
                best = f64::min(cost, best);
            }
            costs[ninter][end] = best;
        }
    }
    info!("process done");

    if log::log_enabled!(log::Level::Trace) {
        for line in pairback.iter() {
            trace!("{line:?}");
        }
        trace!("");
        for line in costs.iter() {
            trace!("{line:?}");
        }
    }

    let mut current = n - 1;
    let mut out: Vec<Vec<f64>> = costs
        .iter()
        .rev()
        .map(|row| {
            let init = current;
            let cost = row[current];
            if cost == f64::INFINITY {
                warn!(
                    "node {current} has infinite cost to start. Stepping to {}",
                    current - 1
                );
                current -= 1;
            } else {
                current = (cost.to_bits() & mask) as usize;
            }
            input[init].clone()
        })
        .collect();
    out.push(input[0].clone());
    out.reverse();
    Ok(out)
}

#[pyo3::pymodule]
mod line_simplify_brute {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pymodule_init]
    fn init(_: &Bound<'_, PyModule>) -> PyResult<()> {
        let _ = env_logger::try_init();
        Ok(())
    }

    #[pyfunction]
    fn simplify_coords_brute(input: Vec<Vec<f64>>, count: usize) -> PyResult<Vec<Vec<f64>>> {
        crate::simplify_coords_brute(&input, count)
            .map_err(|err| PyValueError::new_err(format!("{err}")))
    }
}
