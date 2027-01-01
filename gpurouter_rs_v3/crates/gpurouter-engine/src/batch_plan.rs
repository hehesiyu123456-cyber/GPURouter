// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Deterministic disjoint-ROI batch planner (`batch_plan.rs`) mirrored from
//! Python `gpurouter/engine/batch_plan.py`.
//!
//! Greedily colors routing tasks into batches whose rectangular search windows
//! (ROIs) are pairwise strictly disjoint and whose net indices are pairwise
//! distinct, keeping deterministic first-fit ordering.

use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct BatchTaskSpec {
    pub task_idx: usize,
    pub net_idx: usize,
    pub src_xy: [f64; 2],
    pub dst_xy: [f64; 2],
}

#[derive(Debug, Clone, Default)]
pub struct BatchPlan {
    /// Batches of `task_idx` values in creation order.
    pub batches: Vec<Vec<usize>>,
    /// ROI `(x_min, y_min, x_max, y_max)` in mil for each task index.
    pub rois: Vec<(usize, [f64; 4])>,
    pub max_batch: usize,
}

#[inline]
fn rects_disjoint(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1]
}

/// Group routing tasks into deterministic disjoint-ROI / distinct-net batches.
pub fn plan_batches(
    specs: &[BatchTaskSpec],
    max_batch: usize,
    margin_mil: f64,
) -> BatchPlan {
    let cap = max_batch.max(1);
    let m = margin_mil.max(0.0);
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut rois: Vec<(usize, [f64; 4])> = Vec::with_capacity(specs.len());
    let mut member_rois: Vec<Vec<[f64; 4]>> = Vec::new();
    let mut member_nets: Vec<HashSet<usize>> = Vec::new();
    let mut open_batches: Vec<usize> = Vec::new();

    for spec in specs {
        let roi = [
            spec.src_xy[0].min(spec.dst_xy[0]) - m,
            spec.src_xy[1].min(spec.dst_xy[1]) - m,
            spec.src_xy[0].max(spec.dst_xy[0]) + m,
            spec.src_xy[1].max(spec.dst_xy[1]) + m,
        ];
        rois.push((spec.task_idx, roi));

        let mut placed_pos: Option<usize> = None;
        for (pos, &bi) in open_batches.iter().enumerate() {
            if member_nets[bi].contains(&spec.net_idx) {
                continue;
            }
            if !member_rois[bi].iter().all(|other| rects_disjoint(&roi, other)) {
                continue;
            }
            batches[bi].push(spec.task_idx);
            member_rois[bi].push(roi);
            member_nets[bi].insert(spec.net_idx);
            if batches[bi].len() >= cap {
                placed_pos = Some(pos);
            } else {
                placed_pos = Some(usize::MAX);
            }
            break;
        }

        match placed_pos {
            Some(usize::MAX) => {}
            Some(pos) => {
                open_batches.remove(pos);
            }
            None => {
                let bi = batches.len();
                batches.push(vec![spec.task_idx]);
                member_rois.push(vec![roi]);
                let mut ns = HashSet::new();
                ns.insert(spec.net_idx);
                member_nets.push(ns);
                if cap > 1 {
                    open_batches.push(bi);
                }
            }
        }
    }

    BatchPlan {
        batches,
        rois,
        max_batch: cap,
    }
}



/// Priority-rank input for guide-aware batch scheduling.
///
/// Guided networks receive Priority 0 (first occupancy of corridors),
/// unguided networks receive Priority 1 (original algorithm with soft
/// corridor reserve). When `guided_only` is true, unguided tasks are dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuidePriority {
    pub guided: bool,
    pub priority: i32,
}

/// Partition task indices into Priority 0 / Priority 1 groups while preserving
/// the original deterministic order inside each group.
pub fn plan_guide_priority(
    guided_flags: &[bool],
    original_order: &[usize],
    guided_only: bool,
) -> Vec<usize> {
    let mut guided = Vec::new();
    let mut unguided = Vec::new();
    for &ti in original_order {
        if guided_flags.get(ti).copied().unwrap_or(false) {
            guided.push(ti);
        } else if !guided_only {
            unguided.push(ti);
        }
    }
    guided.extend(unguided);
    guided
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_plan_groups_disjoint_distinct_net_tasks_deterministically() {
        let specs = vec![
            BatchTaskSpec { task_idx: 0, net_idx: 1, src_xy: [0.0, 0.0], dst_xy: [50.0, 50.0] },
            // Disjoint from task 0, distinct net -> joins batch 0
            BatchTaskSpec { task_idx: 1, net_idx: 2, src_xy: [200.0, 200.0], dst_xy: [250.0, 250.0] },
            // Disjoint from 0 & 1, same net as task 0 -> must open batch 1
            BatchTaskSpec { task_idx: 2, net_idx: 1, src_xy: [400.0, 400.0], dst_xy: [450.0, 450.0] },
            // Overlaps task 0 -> must join batch 1 (disjoint from task 2)
            BatchTaskSpec { task_idx: 3, net_idx: 3, src_xy: [20.0, 20.0], dst_xy: [70.0, 70.0] },
        ];
        let p1 = plan_batches(&specs, 4, 20.0);
        let p2 = plan_batches(&specs, 4, 20.0);
        assert_eq!(p1.batches, p2.batches);
        assert_eq!(p1.batches.len(), 2);
        assert_eq!(p1.batches[0], vec![0, 1]);
        assert_eq!(p1.batches[1], vec![2, 3]);
    }
}
