// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Zero-dependency FIPS 180-4 SHA-256 for deterministic routing fingerprints.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0x00]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = String::with_capacity(64);
        for word in self.state {
            for b in word.to_be_bytes() {
                out.push(hex_nibble(b >> 4));
                out.push(hex_nibble(b & 0x0f));
            }
        }
        out
    }
}

fn hex_nibble(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        _ => (b'a' + (n - 10)) as char,
    }
}

pub fn route_fingerprint(
    tracks: &[crate::types::EngineTrack],
    vias: &[crate::types::EngineVia],
) -> String {
    let mut h = Sha256::new();
    let mut t_idx: Vec<usize> = (0..tracks.len()).collect();
    t_idx.sort_by(|&a, &b| {
        let ta = &tracks[a];
        let tb = &tracks[b];
        ta.net
            .cmp(&tb.net)
            .then_with(|| ta.layer.cmp(&tb.layer))
            .then_with(|| ta.width.to_bits().cmp(&tb.width.to_bits()))
            .then_with(|| ta.points.len().cmp(&tb.points.len()))
            .then_with(|| {
                let pa = ta.points.first().copied().unwrap_or([0.0, 0.0]);
                let pb = tb.points.first().copied().unwrap_or([0.0, 0.0]);
                pa[0]
                    .to_bits()
                    .cmp(&pb[0].to_bits())
                    .then_with(|| pa[1].to_bits().cmp(&pb[1].to_bits()))
            })
    });
    for i in t_idx {
        let t = &tracks[i];
        h.update(b"T");
        h.update(t.net.as_bytes());
        h.update(&(t.layer as u32).to_le_bytes());
        h.update(&t.width.to_le_bytes());
        h.update(&[u8::from(t.locked)]);
        for p in &t.points {
            let rx = (p[0] * 1000.0).round() as i64;
            let ry = (p[1] * 1000.0).round() as i64;
            h.update(&rx.to_le_bytes());
            h.update(&ry.to_le_bytes());
        }
    }
    let mut v_idx: Vec<usize> = (0..vias.len()).collect();
    v_idx.sort_by(|&a, &b| {
        let va = &vias[a];
        let vb = &vias[b];
        va.net
            .cmp(&vb.net)
            .then_with(|| va.start_layer.cmp(&vb.start_layer))
            .then_with(|| va.end_layer.cmp(&vb.end_layer))
            .then_with(|| va.x.to_bits().cmp(&vb.x.to_bits()))
            .then_with(|| va.y.to_bits().cmp(&vb.y.to_bits()))
    });
    for i in v_idx {
        let v = &vias[i];
        h.update(b"V");
        h.update(v.net.as_bytes());
        h.update(&(v.start_layer as u32).to_le_bytes());
        h.update(&(v.end_layer as u32).to_le_bytes());
        let rx = (v.x * 1000.0).round() as i64;
        let ry = (v.y * 1000.0).round() as i64;
        h.update(&rx.to_le_bytes());
        h.update(&ry.to_le_bytes());
        h.update(&v.diameter.to_le_bytes());
        h.update(&v.drill.to_le_bytes());
    }
    h.finalize_hex()
}
