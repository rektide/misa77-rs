#![no_main]
use libfuzzer_sys::fuzz_target;
use misa77_fuzz::check_container;
fuzz_target!(|data: &[u8]| check_container(data));
