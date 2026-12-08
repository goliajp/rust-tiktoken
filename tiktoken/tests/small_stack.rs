// The per-thread piece cache is about 1.2 MB. It must be allocated on the heap
// directly; building it on the stack first overflows threads with small stacks
// (async runtime workers, rayon pools) the first time they hit a cache miss.
// A debug build also keeps every inlined variable of the scanning loops in one
// frame, so only one of those frames may be on the stack at a time.

const TEXT: &str = "zxqvbnmlkj unbelievablyxyzzy naïveté";

fn on_small_stack(f: impl FnOnce() -> usize + Send + 'static) {
    let n = std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
    assert!(n > 0);
}

#[test]
fn first_cache_miss_on_small_stack() {
    let enc = tiktoken::get_encoding("o200k_base").unwrap();
    on_small_stack(move || enc.count(TEXT));
    on_small_stack(move || enc.encode(TEXT).len());
    on_small_stack(move || enc.encode_with_ends(TEXT).0.len());
}

#[test]
fn short_and_windowed_text_on_small_stacks() {
    let enc = tiktoken::get_encoding("o200k_base").unwrap();
    for text in [" xyrstr", &TEXT.repeat(64)] {
        let expected = enc.encode(text);
        let expected_len = expected.len();
        let text = text.to_owned();
        on_small_stack(move || {
            assert_eq!(enc.count(&text), expected_len);
            let (ids, ends) = enc.encode_with_ends(&text);
            assert_eq!(ids, expected);
            assert_eq!(ends.len(), expected_len);
            assert_eq!(ends.last().copied(), Some(text.len()));
            let mut actual = Vec::new();
            enc.encode_into(&text, &mut actual);
            assert_eq!(actual, ids);
            actual.len()
        });
    }
}
