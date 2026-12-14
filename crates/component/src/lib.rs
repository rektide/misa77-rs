//! Zero-import WebAssembly Component (`rektide:misa77`) wrapping `misa77`.

use core::cell::RefCell;

use misa77::{
    DecodeConfig, Decoder as CoreDecoder, EncodeConfig, Encoder as CoreEncoder, Error,
    Format as CoreFormat, HeavyCodebook, Level as CoreLevel, decode_container_vec, decode_vec,
    encode_container_vec, encode_vec, inspect_header, unwrap_container_checked,
};

wit_bindgen::generate!({
    world: "misa77",
    path: "wit",
});

use exports::rektide::misa77::codec::{Guest as CodecGuest, GuestDecoder, GuestEncoder};
use exports::rektide::misa77::types::{
    CodecError, CompressOptions, ContainerInfo, DecompressOptions, ErrorCode, Format, HeaderFormat,
    InspectOptions, Level, StreamInfo,
};

fn to_core_level(level: Option<Level>) -> CoreLevel {
    match level.unwrap_or(Level::L3) {
        Level::L1 => CoreLevel::L1,
        Level::L2 => CoreLevel::L2,
        Level::L3 => CoreLevel::L3,
        Level::L4 => CoreLevel::L4,
        Level::L5 => CoreLevel::L5,
        Level::L6 => CoreLevel::L6,
        Level::L11 => CoreLevel::L11,
        Level::L12 => CoreLevel::L12,
        Level::L13 => CoreLevel::L13,
    }
}

fn from_core_level(level: CoreLevel) -> Level {
    match level {
        CoreLevel::L1 => Level::L1,
        CoreLevel::L2 => Level::L2,
        CoreLevel::L3 => Level::L3,
        CoreLevel::L4 => Level::L4,
        CoreLevel::L5 => Level::L5,
        CoreLevel::L6 => Level::L6,
        CoreLevel::L11 => Level::L11,
        CoreLevel::L12 => Level::L12,
        CoreLevel::L13 => Level::L13,
    }
}

fn from_core_format(format: CoreFormat) -> Format {
    match format {
        CoreFormat::Light => Format::Light,
        CoreFormat::Heavy(HeavyCodebook::A) => Format::HeavyA,
        CoreFormat::Heavy(HeavyCodebook::S) => Format::HeavyS,
        CoreFormat::Entropy => Format::Entropy,
    }
}

fn to_decode_config(max_output_size: Option<u64>) -> DecodeConfig {
    DecodeConfig {
        max_output_size: max_output_size.map(|n| usize::try_from(n).unwrap_or(usize::MAX)),
    }
}

fn to_codec_error(err: Error) -> CodecError {
    let code = match err {
        Error::InputTooShort { .. } => ErrorCode::InputTooShort,
        Error::InvalidMagic(_) => ErrorCode::InvalidMagic,
        Error::UnsupportedContainerVersion(_) => ErrorCode::UnsupportedContainerVersion,
        Error::InvalidContainerFlags(_) => ErrorCode::InvalidContainerFlags,
        Error::ContainerFormatMismatch { .. } => ErrorCode::ContainerFormatMismatch,
        Error::InvalidFlags(_) => ErrorCode::InvalidFlags,
        Error::InvalidEntropyTrailer => ErrorCode::InvalidEntropyTrailer,
        Error::UncompressedSizeTooLarge(_) => ErrorCode::UncompressedSizeTooLarge,
        Error::OutputLimitExceeded { .. } => ErrorCode::OutputLimitExceeded,
        Error::BlockTooLarge { .. } => ErrorCode::BlockTooLarge,
        Error::OutputBufferTooSmall { .. } => ErrorCode::OutputBufferTooSmall,
        Error::TrailingInput { .. } => ErrorCode::TrailingInput,
        Error::InvalidLevel(_) => ErrorCode::InvalidLevel,
        Error::UnsupportedLevel(_) => ErrorCode::UnsupportedLevel,
        Error::SourceTooLarge(_) => ErrorCode::SourceTooLarge,
        Error::UnsupportedFormat(_) => ErrorCode::UnsupportedFormat,
        Error::Corrupt(_) => ErrorCode::Corrupt,
        _ => ErrorCode::Unknown,
    };
    CodecError {
        code,
        message: err.to_string(),
    }
}

struct ComponentEncoder {
    inner: RefCell<CoreEncoder>,
    header: RefCell<Option<HeaderFormat>>,
}

impl GuestEncoder for ComponentEncoder {
    fn new(options: CompressOptions) -> Self {
        Self {
            inner: RefCell::new(CoreEncoder::new(EncodeConfig {
                level: to_core_level(options.level),
            })),
            header: RefCell::new(options.header),
        }
    }

    fn level(&self) -> Level {
        from_core_level(self.inner.borrow().level())
    }

    fn set_level(&self, level: Level) {
        self.inner.borrow_mut().set_level(to_core_level(Some(level)));
    }

    fn header(&self) -> Option<HeaderFormat> {
        *self.header.borrow()
    }

    fn set_header(&self, header: Option<HeaderFormat>) {
        *self.header.borrow_mut() = header;
    }

    fn compress(&self, input: Vec<u8>) -> Result<Vec<u8>, CodecError> {
        let mut out = Vec::new();
        let mut enc = self.inner.borrow_mut();
        match *self.header.borrow() {
            Some(HeaderFormat::Msa7) => enc
                .encode_container_into_vec(&input, &mut out)
                .map_err(to_codec_error)?,
            None => enc.encode_into_vec(&input, &mut out).map_err(to_codec_error)?,
        };
        Ok(out)
    }
}

struct ComponentDecoder {
    inner: RefCell<CoreDecoder>,
    default_options: DecompressOptions,
}

impl ComponentDecoder {
    fn decode_inner(&self, input: &[u8], options: DecompressOptions) -> Result<Vec<u8>, CodecError> {
        let cfg = to_decode_config(options.max_output_size);
        let stream = match options.header {
            Some(HeaderFormat::Msa7) => {
                let (_ch, _hdr, stream) =
                    unwrap_container_checked(input).map_err(to_codec_error)?;
                stream
            }
            None => input,
        };
        let mut out = Vec::new();
        self.inner
            .borrow_mut()
            .decode_into_vec(stream, &mut out, cfg)
            .map_err(to_codec_error)?;
        Ok(out)
    }
}

impl GuestDecoder for ComponentDecoder {
    fn new(options: DecompressOptions) -> Self {
        Self {
            inner: RefCell::new(CoreDecoder::new()),
            default_options: options,
        }
    }

    fn decompress(&self, input: Vec<u8>) -> Result<Vec<u8>, CodecError> {
        self.decode_inner(&input, self.default_options)
    }

    fn decompress_with(
        &self,
        input: Vec<u8>,
        options: DecompressOptions,
    ) -> Result<Vec<u8>, CodecError> {
        self.decode_inner(&input, options)
    }
}

struct Component;

impl CodecGuest for Component {
    type Encoder = ComponentEncoder;
    type Decoder = ComponentDecoder;

    fn compress(input: Vec<u8>, options: CompressOptions) -> Result<Vec<u8>, CodecError> {
        let cfg = EncodeConfig {
            level: to_core_level(options.level),
        };
        match options.header {
            Some(HeaderFormat::Msa7) => encode_container_vec(&input, cfg).map_err(to_codec_error),
            None => encode_vec(&input, cfg).map_err(to_codec_error),
        }
    }

    fn decompress(input: Vec<u8>, options: DecompressOptions) -> Result<Vec<u8>, CodecError> {
        let cfg = to_decode_config(options.max_output_size);
        match options.header {
            Some(HeaderFormat::Msa7) => decode_container_vec(&input, cfg).map_err(to_codec_error),
            None => decode_vec(&input, cfg).map_err(to_codec_error),
        }
    }

    fn inspect(input: Vec<u8>, options: InspectOptions) -> Result<StreamInfo, CodecError> {
        match options.header {
            Some(HeaderFormat::Msa7) => {
                let (ch, hdr, _stream) =
                    unwrap_container_checked(&input).map_err(to_codec_error)?;
                Ok(StreamInfo {
                    uncompressed_len: hdr.uncompressed_len,
                    format: from_core_format(hdr.format),
                    is_small: hdr.is_small(),
                    container: Some(ContainerInfo {
                        version: ch.version as u8,
                        flags: ch.flags,
                    }),
                })
            }
            None => {
                let hdr = inspect_header(&input).map_err(to_codec_error)?;
                Ok(StreamInfo {
                    uncompressed_len: hdr.uncompressed_len,
                    format: from_core_format(hdr.format),
                    is_small: hdr.is_small(),
                    container: None,
                })
            }
        }
    }
}

export!(Component);
