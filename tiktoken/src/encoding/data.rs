use std::sync::{Arc, Mutex, Weak};

use crate::hash::FxHashMap;
use crate::vocab::Vocab;

/// Parse a chain of zstd-compressed `.tkv.zst` frames into a rank map.
///
/// A chain is one frame for a self-contained vocabulary, or a base frame
/// followed by a tail frame for one of the three rank-aligned extensions
/// (llama3 over cl100k_base, glm5 over glm4, p50k_base over r50k_base).
///
/// Frame layout, after zstd decompression:
///
/// ```text
/// "TKV1"      4 B    magic
/// n_tokens    4 B    u32 LE
/// rank0       4 B    u32 LE   rank of this frame's first token
/// lengths     varint x n_tokens, in rank order
/// body        token bytes, grouped by length class (ascending),
///             each class in rank order
/// ```
///
/// Ranks are consecutive within a frame, so the rank of the `i`-th token is
/// `rank0 + i` and no rank column is stored. The body is grouped by length
/// rather than laid out in rank order because the length block is read first
/// and already says which class each token comes from — the regrouping is free
/// and compresses better. Files are produced by `vocabs/tools/build_tkv.py`.
///
/// The data is embedded at compile time, so malformed input is a build defect,
/// not a runtime condition: this panics rather than returning an error.
pub(crate) fn parse_tkv(chain: &[&[u8]]) -> FxHashMap<Vec<u8>, u32> {
    let mut ranks = FxHashMap::default();
    for frame in chain {
        let mut decoder =
            ruzstd::decoding::StreamingDecoder::new(*frame).expect("zstd decompression failed");
        let mut data = Vec::new();
        std::io::Read::read_to_end(&mut decoder, &mut data).expect("zstd decompression failed");
        insert_frame(&data, &mut ranks);
    }
    ranks
}

/// The vocabulary of `chain`, built once for all encodings that name the
/// same `key` and kept while any of them is alive. Encodings that differ only
/// in special tokens (o200k_base and o200k_harmony, for one) then share its
/// tables, and the merge results cached in them.
pub(crate) fn shared_vocab(key: &'static str, chain: &[&[u8]]) -> Arc<Vocab> {
    static BUILT: Mutex<Vec<(&'static str, Weak<Vocab>)>> = Mutex::new(Vec::new());
    let find = |built: &[(&'static str, Weak<Vocab>)]| {
        built
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| v.upgrade())
    };
    if let Some(v) = find(&BUILT.lock().unwrap()) {
        return v;
    }
    // built outside the lock, so that other vocabularies load meanwhile
    let entries: Vec<(Vec<u8>, u32)> = parse_tkv(chain).into_iter().collect();
    let vocab = Arc::new(Vocab::from_entries(entries));
    let mut built = BUILT.lock().unwrap();
    if let Some(v) = find(&built) {
        return v;
    }
    built.retain(|(_, v)| v.strong_count() > 0);
    built.push((key, Arc::downgrade(&vocab)));
    vocab
}

/// Decode one decompressed TKV1 frame into `ranks`.
fn insert_frame(data: &[u8], ranks: &mut FxHashMap<Vec<u8>, u32>) {
    assert_eq!(&data[..4], b"TKV1", "bad vocabulary frame magic");
    let n_tokens = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let rank0 = u32::from_le_bytes(data[8..12].try_into().unwrap());

    let mut pos = 12;
    let mut lengths = Vec::with_capacity(n_tokens);
    let mut max_len = 0usize;
    for _ in 0..n_tokens {
        let mut len = 0usize;
        let mut shift = 0;
        loop {
            let byte = data[pos];
            pos += 1;
            len |= ((byte & 0x7F) as usize) << shift;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        max_len = max_len.max(len);
        lengths.push(len);
    }

    // where each length class starts in the body
    let mut cursors = vec![0usize; max_len + 1];
    for &len in &lengths {
        cursors[len] += 1;
    }
    let mut at = pos;
    for (len, cursor) in cursors.iter_mut().enumerate() {
        let count = *cursor;
        *cursor = at;
        at += len * count;
    }
    assert_eq!(at, data.len(), "vocabulary frame body length mismatch");

    ranks.reserve(n_tokens);
    for (i, &len) in lengths.iter().enumerate() {
        let start = cursors[len];
        cursors[len] = start + len;
        ranks.insert(data[start..start + len].to_vec(), rank0 + i as u32);
    }
}
