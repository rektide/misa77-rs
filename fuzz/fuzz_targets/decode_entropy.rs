#![no_main]
use libfuzzer_sys::fuzz_target;
use misa77_fuzz::{Family, check_raw};
fuzz_target!(|data: &[u8]| check_raw(Family::Entropy, data));
