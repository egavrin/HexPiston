use base64::{Engine, engine::general_purpose::STANDARD};
use sha2::{Digest, Sha256};
use std::ffi::{CStr, OsStr, c_char, c_int};
use std::fs::File;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::{ptr, slice, str};
use tiktoken::CoreBPE;

// Qwen4Tokenizer.pat_str from the pinned tokenization_qwen4.py.
const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+|\s+(?!\S)|\s+",
);
const VOCAB_SIZE: usize = 248320;
const BASE_SIZE: usize = 248044;
const FILE_SIZE: u64 = 4827458;
const SHA256: &str = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315";

// tokenizer_config.json names consecutive control IDs starting at BASE_SIZE.
const NAMED: &[&str] = &[
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
    "<|audio_pad|>",
];

pub struct Tokenizer {
    bpe: CoreBPE,
    // Upstream exposes encoding, but keeps its byte decoder private.
    token_bytes: Vec<u8>,
    offsets: Vec<usize>,
}

impl Tokenizer {
    fn open(path: &Path) -> Option<Self> {
        let file = File::open(path).ok()?;
        if file.metadata().ok()?.len() != FILE_SIZE {
            return None;
        }
        let mut data = Vec::with_capacity(FILE_SIZE as usize);
        file.take(FILE_SIZE + 1).read_to_end(&mut data).ok()?;
        if format!("{:x}", Sha256::digest(&data)) != SHA256 {
            return None;
        }

        let mut ranks = Vec::with_capacity(BASE_SIZE);
        let mut offsets = Vec::with_capacity(VOCAB_SIZE + 1);
        let mut token_bytes = Vec::new();
        for line in str::from_utf8(&data).ok()?.lines() {
            let (encoded, rank) = line.split_once(' ')?;
            let bytes = STANDARD.decode(encoded).ok()?;
            offsets.push(token_bytes.len());
            token_bytes.extend_from_slice(&bytes);
            ranks.push((bytes, rank.parse::<u32>().ok()?));
        }
        let mut specials = Vec::with_capacity(VOCAB_SIZE - BASE_SIZE);
        for id in BASE_SIZE..VOCAB_SIZE {
            let name = match NAMED.get(id - BASE_SIZE) {
                Some(name) => name.to_string(),
                None => format!("<|reserved_token_{id}|>"),
            };
            offsets.push(token_bytes.len());
            token_bytes.extend_from_slice(name.as_bytes());
            specials.push((name, id as u32));
        }
        offsets.push(token_bytes.len());
        let bpe = CoreBPE::new::<_, _, Vec<(String, (u32, u32))>>(ranks, specials, PATTERN).ok()?;
        Some(Self {
            bpe,
            token_bytes,
            offsets,
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn qx_tokenizer_open(path: *const c_char) -> *mut Tokenizer {
    if path.is_null() {
        return ptr::null_mut();
    }
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    Tokenizer::open(Path::new(OsStr::from_bytes(bytes))).map_or(ptr::null_mut(), |tokenizer| {
        Box::into_raw(Box::new(tokenizer))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn qx_tokenizer_close(tokenizer: *mut Tokenizer) {
    if !tokenizer.is_null() {
        drop(unsafe { Box::from_raw(tokenizer) });
    }
}

unsafe fn copy_result<T: Copy>(values: &[T], output: *mut T, capacity: usize) -> i64 {
    if !output.is_null() && capacity >= values.len() {
        unsafe { ptr::copy_nonoverlapping(values.as_ptr(), output, values.len()) };
    }
    values.len() as i64
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn qx_tokenizer_encode(
    tokenizer: *const Tokenizer,
    utf8: *const c_char,
    length: usize,
    allow_special: c_int,
    ids: *mut u32,
    capacity: usize,
) -> i64 {
    let Some(tokenizer) = (unsafe { tokenizer.as_ref() }) else {
        return -1;
    };
    if !matches!(allow_special, 0 | 1) || length > isize::MAX as usize {
        return -1;
    }
    if length == 0 {
        return 0;
    }
    if utf8.is_null() {
        return -1;
    }
    let bytes = unsafe { slice::from_raw_parts(utf8.cast::<u8>(), length) };
    let Ok(text) = str::from_utf8(bytes) else {
        return -1;
    };
    // Upstream encoding can panic when its regex engine reaches a matching limit.
    let encoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if allow_special == 1 {
            tokenizer.bpe.encode_with_special_tokens(text)
        } else {
            tokenizer.bpe.encode_ordinary(text)
        }
    }));
    match encoded {
        Ok(values) => unsafe { copy_result(&values, ids, capacity) },
        Err(_) => -1,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn qx_tokenizer_decode_token(
    tokenizer: *const Tokenizer,
    id: u32,
    bytes: *mut c_char,
    capacity: usize,
) -> i64 {
    let Some(tokenizer) = (unsafe { tokenizer.as_ref() }) else {
        return -1;
    };
    let index = id as usize;
    if index >= VOCAB_SIZE {
        return -1;
    }
    let start = tokenizer.offsets[index];
    let end = tokenizer.offsets[index + 1];
    unsafe { copy_result(&tokenizer.token_bytes[start..end], bytes.cast(), capacity) }
}

#[unsafe(no_mangle)]
pub extern "C" fn qx_tokenizer_is_eos(id: u32) -> c_int {
    i32::from(matches!(id, 248046 | 248044))
}
