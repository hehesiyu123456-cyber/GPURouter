// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPURouter v2.4 Rust Phase 1 — deterministic static 2D BVH.
// License: MITNC-1.0. Pure CPU, zero external crates.
//
// Deterministic construction: every level splits on the axis with the larger
// extent (fixed rule, not adaptive), sorts by (center_axis, center_other, id)
// with a total order, and splits at the median index. No randomness, no
// allocator-address dependence, identical output across runs and platforms.

pub const LEAF_CAP: usize = 8;

#[derive(Clone, Copy)]
pub struct Node {
    pub bbox: [f64; 4],
    pub left: u32,
    pub right: u32,
    pub start: u32,
    pub count: u32,
}

pub struct Bvh {
    pub nodes: Vec<Node>,
    pub order: Vec<u32>,
    pub root: u32,
}

impl Bvh {
    pub fn empty() -> Bvh {
        Bvh {
            nodes: Vec::new(),
            order: Vec::new(),
            root: u32::MAX,
        }
    }

    pub fn build(bboxes: &[[f64; 4]]) -> Bvh {
        let n = bboxes.len();
        if n == 0 {
            return Bvh::empty();
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes: Vec<Node> = Vec::with_capacity(2 * n);
        let root = build_node(bboxes, &mut order, 0, n, &mut nodes);
        Bvh {
            nodes,
            order,
            root,
        }
    }

    /// Collect every primitive index whose leaf bbox overlaps `q`.
    pub fn query_into(&self, q: &[f64; 4], out: &mut Vec<u32>) {
        out.clear();
        if self.root == u32::MAX {
            return;
        }
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(self.root);
        while let Some(ni) = stack.pop() {
            let node = self.nodes[ni as usize];
            if !bbox_overlap(&node.bbox, q) {
                continue;
            }
            if node.left == u32::MAX {
                let s = node.start as usize;
                let e = s + node.count as usize;
                for k in s..e {
                    out.push(self.order[k]);
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }
}

#[inline]
fn bbox_overlap(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

fn build_node(
    bboxes: &[[f64; 4]],
    order: &mut [u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<Node>,
) -> u32 {
    let idx = nodes.len() as u32;
    nodes.push(Node {
        bbox: [0.0; 4],
        left: u32::MAX,
        right: u32::MAX,
        start: start as u32,
        count: (end - start) as u32,
    });

    let mut bb = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for k in start..end {
        let b = bboxes[order[k] as usize];
        if b[0] < bb[0] {
            bb[0] = b[0];
        }
        if b[1] < bb[1] {
            bb[1] = b[1];
        }
        if b[2] > bb[2] {
            bb[2] = b[2];
        }
        if b[3] > bb[3] {
            bb[3] = b[3];
        }
    }
    nodes[idx as usize].bbox = bb;

    if end - start <= LEAF_CAP {
        return idx;
    }

    let ext_x = bb[2] - bb[0];
    let ext_y = bb[3] - bb[1];
    let axis_x = ext_x >= ext_y;

    let slice = &mut order[start..end];
    slice.sort_by(|&a, &b| {
        let ba = bboxes[a as usize];
        let bb2 = bboxes[b as usize];
        let cax = (ba[0] + ba[2]) * 0.5;
        let cay = (ba[1] + ba[3]) * 0.5;
        let cbx = (bb2[0] + bb2[2]) * 0.5;
        let cby = (bb2[1] + bb2[3]) * 0.5;
        let ord = if axis_x {
            cax.partial_cmp(&cbx)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(cay.partial_cmp(&cby).unwrap_or(std::cmp::Ordering::Equal))
        } else {
            cay.partial_cmp(&cby)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(cax.partial_cmp(&cbx).unwrap_or(std::cmp::Ordering::Equal))
        };
        ord.then(a.cmp(&b))
    });

    let mid = start + (end - start) / 2;
    let l = build_node(bboxes, order, start, mid, nodes);
    let r = build_node(bboxes, order, mid, end, nodes);
    nodes[idx as usize].left = l;
    nodes[idx as usize].right = r;
    idx
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_finds_overlapping_pair() {
        let mut bbs: Vec<[f64; 4]> = Vec::new();
        for i in 0..200 {
            let x = (i as f64) * 100.0;
            bbs.push([x, 0.0, x + 10.0, 10.0]);
        }
        bbs[50] = [5000.0, 0.0, 5010.0, 10.0];
        bbs[51] = [5005.0, 0.0, 5015.0, 10.0];
        let bvh = Bvh::build(&bbs);
        let mut out = Vec::new();
        bvh.query_into(&bbs[50], &mut out);
        assert!(out.contains(&51), "expected 51 in {:?}", out);
    }
}
