//! Thin `wasm-bindgen` adapter over `misa77` for the `misa77` npm package.

use misa77::{
    DecodeConfig, Decoder, EncodeConfig, Encoder, Error, Header, Level, decode_container_vec,
    decode_vec, encode_container_vec, encode_vec, inspect_header, unwrap_container_checked,
};
use wasm_bindgen::prelude::*;

fn error_code(err: &Error) -> &'static str {
    match err {
        Error::InputTooShort { .. } => "INPUT_TOO_SHORT",
        Error::InvalidMagic(_) => "INVALID_MAGIC",
        Error::UnsupportedContainerVersion(_) => "UNSUPPORTED_CONTAINER_VERSION",
        Error::InvalidContainerFlags(_) => "INVALID_CONTAINER_FLAGS",
        Error::ContainerFormatMismatch { .. } => "CONTAINER_FORMAT_MISMATCH",
        Error::InvalidFlags(_) => "INVALID_FLAGS",
        Error::InvalidEntropyTrailer => "INVALID_ENTROPY_TRAILER",
        Error::UncompressedSizeTooLarge(_) => "UNCOMPRESSED_SIZE_TOO_LARGE",
        Error::OutputLimitExceeded { .. } => "OUTPUT_LIMIT_EXCEEDED",
        Error::BlockTooLarge { .. } => "BLOCK_TOO_LARGE",
        Error::OutputBufferTooSmall { .. } => "OUTPUT_BUFFER_TOO_SMALL",
        Error::TrailingInput { .. } => "TRAILING_INPUT",
        Error::InvalidLevel(_) => "INVALID_LEVEL",
        Error::UnsupportedLevel(_) => "UNSUPPORTED_LEVEL",
        Error::SourceTooLarge(_) => "SOURCE_TOO_LARGE",
        Error::UnsupportedFormat(_) => "UNSUPPORTED_FORMAT",
        Error::Corrupt(_) => "CORRUPT",
        _ => "UNKNOWN",
    }
}

fn to_js_err(err: Error) -> JsValue {
    JsValue::from_str(&format!("{}\n{err}", error_code(&err)))
}

fn parse_level(level: i32) -> Result<Level, JsValue> {
    Level::from_i32(level).map_err(to_js_err)
}

fn parse_decode_config(max_output_size: Option<f64>) -> Result<DecodeConfig, JsValue> {
    let Some(limit) = max_output_size else {
        return Ok(DecodeConfig::default());
    };
    if !limit.is_finite() || limit < 0.0 || limit.fract() != 0.0 {
        return Err(JsValue::from_str(
            "INVALID_OPTION\nmaxOutputSize must be a non-negative integer",
        ));
    }
    let cap = if limit >= usize::MAX as f64 {
        usize::MAX
    } else {
        limit as usize
    };
    Ok(DecodeConfig {
        max_output_size: Some(cap),
    })
}

/// Low-level inspection result unpacked by the handwritten ESM wrapper.
#[wasm_bindgen]
pub struct RawInspectInfo {
    uncompressed_len: f64,
    format_flags: u8,
    is_small: bool,
    has_container: bool,
    container_version: u8,
    container_flags: u8,
}

#[wasm_bindgen]
impl RawInspectInfo {
    #[wasm_bindgen(getter, js_name = uncompressedLen)]
    pub fn uncompressed_len(&self) -> f64 {
        self.uncompressed_len
    }

    #[wasm_bindgen(getter, js_name = formatFlags)]
    pub fn format_flags(&self) -> u8 {
        self.format_flags
    }

    #[wasm_bindgen(getter, js_name = isSmall)]
    pub fn is_small(&self) -> bool {
        self.is_small
    }

    #[wasm_bindgen(getter, js_name = hasContainer)]
    pub fn has_container(&self) -> bool {
        self.has_container
    }

    #[wasm_bindgen(getter, js_name = containerVersion)]
    pub fn container_version(&self) -> u8 {
        self.container_version
    }

    #[wasm_bindgen(getter, js_name = containerFlags)]
    pub fn container_flags(&self) -> u8 {
        self.container_flags
    }
}

fn build_inspect_info(hdr: Header, container: Option<(u8, u8)>) -> RawInspectInfo {
    let (has_container, container_version, container_flags) = match container {
        Some((version, flags)) => (true, version, flags),
        None => (false, 0, 0),
    };
    RawInspectInfo {
        uncompressed_len: hdr.uncompressed_len as f64,
        format_flags: hdr.format.flags(),
        is_small: hdr.is_small(),
        has_container,
        container_version,
        container_flags,
    }
}

#[wasm_bindgen(js_name = compressRawOrContainer)]
pub fn compress(input: &[u8], level: i32, container: bool) -> Result<Vec<u8>, JsValue> {
    let cfg = EncodeConfig {
        level: parse_level(level)?,
    };
    if container {
        encode_container_vec(input, cfg).map_err(to_js_err)
    } else {
        encode_vec(input, cfg).map_err(to_js_err)
    }
}

#[wasm_bindgen(js_name = decompressRawOrContainer)]
pub fn decompress(
    input: &[u8],
    container: bool,
    max_output_size: Option<f64>,
) -> Result<Vec<u8>, JsValue> {
    let cfg = parse_decode_config(max_output_size)?;
    if container {
        decode_container_vec(input, cfg).map_err(to_js_err)
    } else {
        decode_vec(input, cfg).map_err(to_js_err)
    }
}

#[wasm_bindgen(js_name = inspectRawOrContainer)]
pub fn inspect(input: &[u8], container: bool) -> Result<RawInspectInfo, JsValue> {
    if container {
        let (ch, hdr, _stream) = unwrap_container_checked(input).map_err(to_js_err)?;
        Ok(build_inspect_info(hdr, Some((ch.version as u8, ch.flags))))
    } else {
        let hdr = inspect_header(input).map_err(to_js_err)?;
        Ok(build_inspect_info(hdr, None))
    }
}

/// Reusable encoder handle retaining hash tables and scratch across calls.
#[wasm_bindgen]
pub struct WasmEncoder {
    inner: Encoder,
}

#[wasm_bindgen]
impl WasmEncoder {
    #[wasm_bindgen(constructor)]
    pub fn new(level: i32) -> Result<Self, JsValue> {
        let level = parse_level(level)?;
        Ok(Self {
            inner: Encoder::new(EncodeConfig { level }),
        })
    }

    #[wasm_bindgen(getter)]
    pub fn level(&self) -> u8 {
        self.inner.level().as_u8()
    }

    #[wasm_bindgen(js_name = setLevel)]
    pub fn set_level(&mut self, level: i32) -> Result<(), JsValue> {
        self.inner.set_level(parse_level(level)?);
        Ok(())
    }

    pub fn compress(&mut self, input: &[u8], container: bool) -> Result<Vec<u8>, JsValue> {
        let mut out = Vec::new();
        if container {
            self.inner
                .encode_container_into_vec(input, &mut out)
                .map_err(to_js_err)?;
        } else {
            self.inner
                .encode_into_vec(input, &mut out)
                .map_err(to_js_err)?;
        }
        Ok(out)
    }
}

/// Reusable decoder handle retaining Entropy scratch across calls.
#[wasm_bindgen]
pub struct WasmDecoder {
    inner: Decoder,
}

#[wasm_bindgen]
impl WasmDecoder {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Decoder::new(),
        }
    }

    pub fn decompress(
        &mut self,
        input: &[u8],
        container: bool,
        max_output_size: Option<f64>,
    ) -> Result<Vec<u8>, JsValue> {
        let cfg = parse_decode_config(max_output_size)?;
        let stream = if container {
            let (_ch, _hdr, stream) = unwrap_container_checked(input).map_err(to_js_err)?;
            stream
        } else {
            input
        };
        let mut out = Vec::new();
        self.inner
            .decode_into_vec(stream, &mut out, cfg)
            .map_err(to_js_err)?;
        Ok(out)
    }
}

impl Default for WasmDecoder {
    fn default() -> Self {
        Self::new()
    }
}
