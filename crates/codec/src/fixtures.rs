//! Deterministic day-one fixtures shared by unit tests, Criterion benches, and `xtask`.

use alloc::{vec, vec::Vec};

/// Named fixture descriptor.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FixtureSpec {
    pub name: &'static str,
    pub len: usize,
}

/// Standard throughput & interop fixture list.
pub const STANDARD_FIXTURES: &[FixtureSpec] = &[
    FixtureSpec {
        name: "ramp256",
        len: 256,
    },
    FixtureSpec {
        name: "walk64k",
        len: 65_536,
    },
    FixtureSpec {
        name: "rep1m",
        len: 1_048_576,
    },
    FixtureSpec {
        name: "mixed1m",
        len: 1_048_576,
    },
    FixtureSpec {
        name: "incomp1m",
        len: 1_048_576,
    },
];

/// Edge sizes exercising small-mode cutoffs, varint 255 boundaries, max light
/// distance (65568), and 256 KiB entropy block boundaries.
pub const EDGE_SIZES: &[usize] = &[
    0, 1, 31, 32, 33, 34, 64, 65, 127, 128, 129, 255, 256, 262, 1024, 65_568, 262_143, 262_144,
    262_145,
];

/// Generate one of the standard named fixtures deterministically.
#[must_use]
pub fn generate_named(name: &str) -> Option<Vec<u8>> {
    match name {
        "ramp256" => Some(ramp256()),
        "walk64k" => Some(walk64k()),
        "rep1m" => Some(rep1m()),
        "mixed1m" => Some(mixed1m()),
        "incomp1m" => Some(incomp1m()),
        _ => None,
    }
}

/// `bytes(range(64)) * 4` — the 256-byte worked example from `design/port/codec0.gpt62a.md`.
#[must_use]
pub fn ramp256() -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    for _ in 0..4 {
        for b in 0..64u8 {
            out.push(b);
        }
    }
    out
}

/// Exact 128-byte upstream Level-3 raw stream for [`ramp256`] (documented in `codec0.gpt62a.md`).
#[must_use]
pub fn worked_ramp256_l3_raw() -> Vec<u8> {
    let mut out = Vec::with_capacity(128);
    // 8-byte header: n = 256, flags = 0x00 (Light)
    out.extend_from_slice(&256u64.to_le_bytes());
    // 8-byte suffix count: s = 32
    out.extend_from_slice(&32u64.to_le_bytes());
    // 16-byte control stream
    out.extend_from_slice(&[
        0xfd, 0x1f, 0x00, 0x39, // l=64, m=32, d=64
        0x1d, 0x1f, 0x00, // l=0,  m=32, d=64
        0x1d, 0x5f, 0x00, // l=0,  m=32, d=128
        0x1d, 0x5f, 0x00, // l=0,  m=32, d=128
        0x1d, 0x5f, 0x00, // l=0,  m=32, d=128
    ]);
    // 64-byte literal run: 00..3f
    for b in 0..64u8 {
        out.push(b);
    }
    // 32-byte raw suffix: 20..3f
    for b in 32..64u8 {
        out.push(b);
    }
    debug_assert_eq!(out.len(), 128);
    out
}

/// Exact 119-byte upstream Level-6 (Heavy, codebook S) raw stream for [`ramp256`]
/// (documented in `design/port/codec0.gpt62a.md`).
#[must_use]
pub fn worked_ramp256_l6_raw() -> Vec<u8> {
    let mut out = Vec::with_capacity(119);
    // 8-byte header: n = 256, flags = 0x05 (Heavy, codebook S)
    let hdr = 256u64 | (0x05u64 << 56);
    out.extend_from_slice(&hdr.to_le_bytes());
    // 9-byte block header: tok_cnt = 4, off_cnt = 1, lit_cnt = 97
    out.extend_from_slice(&[4, 0, 0, 1, 0, 0, 97, 0, 0]);
    // 4 command bytes in codebook S: L(64,0), S(1,15), R(0,128), R(0,16)
    out.extend_from_slice(&[0x06, 0xaf, 0x13, 0x10]);
    // 1 offset byte: 0x1f => dist = 33 + 31 = 64
    out.push(0x1f);
    // 64 literals for L(64,0): 00..3f
    for b in 0..64u8 {
        out.push(b);
    }
    // 1 literal for S(1,15): 00
    out.push(0x00);
    // 32 trailing literals: 20..3f
    for b in 32..64u8 {
        out.push(b);
    }
    debug_assert_eq!(out.len(), 119);
    out
}

/// 65,536-byte 4-channel random walk (`walk[i] = walk[i-4] + {-1, 0, +1}`).
#[must_use]
pub fn walk64k() -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(65_536);
    out.extend_from_slice(&[0, 1, 2, 3]);
    let mut rng = XorShift64::new(77);
    for i in 4..65_536 {
        let step = (rng.next_u64() % 3) as i8 - 1;
        out.push(out[i - 4].wrapping_add(step as u8));
    }
    out
}

/// 1 MiB structured repetitive log-like text with varying IDs and counters.
#[must_use]
pub fn rep1m() -> Vec<u8> {
    generate_structured_text(1_048_576, 0x1122_3344_5566_7788)
}

/// 1 MiB mixed workload: alternating 4 KiB spans of structured text, 4-channel walk, and noise.
#[must_use]
pub fn mixed1m() -> Vec<u8> {
    let total = 1_048_576usize;
    let span = 4096usize;
    let mut out = Vec::with_capacity(total);
    let text = generate_structured_text(span, 0xAAAA_BBBB_CCCC_DDDD);
    let mut rng = XorShift64::new(0x77_0001_2345);
    let mut walk_state = [10u8, 40, 90, 180];

    let mut block_idx = 0usize;
    while out.len() < total {
        let rem = (total - out.len()).min(span);
        match block_idx % 3 {
            0 => {
                // Slightly perturbed structured text so blocks differ subtly
                let shift = (block_idx * 17) % text.len();
                for i in 0..rem {
                    out.push(text[(i + shift) % text.len()]);
                }
            }
            1 => {
                for i in 0..rem {
                    let ch = i & 3;
                    let step = (rng.next_u64() % 3) as i8 - 1;
                    walk_state[ch] = walk_state[ch].wrapping_add(step as u8);
                    out.push(walk_state[ch]);
                }
            }
            _ => {
                let mut i = 0;
                while i < rem {
                    let w = rng.next_u64().to_le_bytes();
                    let take = (rem - i).min(8);
                    out.extend_from_slice(&w[..take]);
                    i += take;
                }
            }
        }
        block_idx += 1;
    }
    out
}

/// 1 MiB deterministic high-entropy noise (xorshift64*).
#[must_use]
pub fn incomp1m() -> Vec<u8> {
    let mut out = Vec::with_capacity(1_048_576);
    let mut rng = XorShift64::new(0xDEAD_BEEF_CAFE_BABE);
    while out.len() < 1_048_576 {
        out.extend_from_slice(&rng.next_u64().to_le_bytes());
    }
    out
}

/// Deterministic edge-size plaintext payload.
#[must_use]
pub fn edge_payload(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut rng = XorShift64::new(seed ^ (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut i = 0usize;
    while i < len {
        // Mix short repeating motifs and pseudo-random runs to trigger matches & literals.
        if i >= 48 && (rng.next_u64() & 3) == 0 {
            let d = 33 + (rng.next_u64() as usize % (i - 33).clamp(1, 4096));
            let m = 4 + (rng.next_u64() as usize % 29);
            let take = m.min(len - i);
            for k in 0..take {
                out[i + k] = out[i + k - d];
            }
            i += take;
        } else {
            out[i] = (rng.next_u64() & 0xff) as u8;
            i += 1;
        }
    }
    out
}

fn generate_structured_text(len: usize, seed: u64) -> Vec<u8> {
    const PREFIXES: &[&[u8]] = &[
        b"2026-12-07T04:00:00Z INFO  codec::light seq=",
        b"2026-12-07T04:00:01Z DEBUG codec::heavy blk=",
        b"2026-12-07T04:00:02Z WARN  codec::huff  sym=",
        b"2026-12-07T04:00:03Z TRACE codec::delta str=",
    ];
    const SUFFIX: &[u8] = b" status=ok ratio=0.4259 dist=64 match=32 lit=7\n";
    let mut out = Vec::with_capacity(len);
    let mut rng = XorShift64::new(seed);
    let mut n = 0u64;
    while out.len() < len {
        let p = PREFIXES[(rng.next_u64() as usize) % PREFIXES.len()];
        let take_p = p.len().min(len - out.len());
        out.extend_from_slice(&p[..take_p]);
        if out.len() >= len {
            break;
        }
        // Write 6-digit hex counter
        let mut num = [b'0'; 6];
        let v = n.wrapping_add(rng.next_u64() & 0x3f);
        for (k, slot) in num.iter_mut().enumerate() {
            let nib = ((v >> ((5 - k) * 4)) & 0xF) as u8;
            *slot = if nib < 10 { b'0' + nib } else { b'a' + (nib - 10) };
        }
        let take_n = num.len().min(len - out.len());
        out.extend_from_slice(&num[..take_n]);
        if out.len() >= len {
            break;
        }
        let take_s = SUFFIX.len().min(len - out.len());
        out.extend_from_slice(&SUFFIX[..take_s]);
        n = n.wrapping_add(1);
    }
    out
}

struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}
