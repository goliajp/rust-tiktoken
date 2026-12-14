use std::sync::{Arc, Mutex, Weak};

#[cfg(test)]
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
#[cfg(test)]
pub(crate) fn parse_tkv(chain: &[&[u8]]) -> FxHashMap<Vec<u8>, u32> {
    let frames = decompress(chain);
    let entries = entries(&frames);
    let ranks: FxHashMap<Vec<u8>, u32> = entries.iter().map(|&(t, r)| (t.to_vec(), r)).collect();
    assert_eq!(ranks.len(), entries.len(), "a token occurs twice");
    ranks
}

/// The vocabulary of a chain of frames (see [`parse_tkv`] for the layout).
/// Tokens go from the decompressed frames straight into the tables.
pub(crate) fn vocab(chain: &[&[u8]]) -> Vocab {
    let frames = decompress(chain);
    Vocab::from_entries(entries(&frames))
}

fn decompress(chain: &[&[u8]]) -> Vec<Vec<u8>> {
    chain
        .iter()
        .map(|frame| {
            let mut decoder =
                ruzstd::decoding::StreamingDecoder::new(*frame).expect("zstd decompression failed");
            let mut data = Vec::new();
            std::io::Read::read_to_end(&mut decoder, &mut data).expect("zstd decompression failed");
            data
        })
        .collect()
}

/// Every token of the decompressed frames with its rank.
fn entries(frames: &[Vec<u8>]) -> Vec<(&[u8], u32)> {
    let mut out = Vec::new();
    for data in frames {
        frame_entries(data, &mut out);
    }
    out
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
    let vocab = Arc::new(vocab(chain));
    let mut built = BUILT.lock().unwrap();
    if let Some(v) = find(&built) {
        return v;
    }
    built.retain(|(_, v)| v.strong_count() > 0);
    built.push((key, Arc::downgrade(&vocab)));
    vocab
}

/// The tokens of one decompressed TKV1 frame, appended to `out`.
fn frame_entries<'a>(data: &'a [u8], out: &mut Vec<(&'a [u8], u32)>) {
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

    out.reserve(n_tokens);
    for (i, &len) in lengths.iter().enumerate() {
        let start = cursors[len];
        cursors[len] = start + len;
        out.push((&data[start..start + len], rank0 + i as u32));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn embedded_frames_need_no_checksum_decoder() {
        for (name, chain) in crate::encoding::vocab_oracle::chains() {
            for frame in chain {
                // Bit 2 of the zstd frame descriptor signals a content checksum.
                assert_eq!(frame[4] & 4, 0, "{name} needs checksum support");
            }
        }
    }
}
