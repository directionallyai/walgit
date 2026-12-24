//! What the contract suite cannot see: multi-chunk behaviour, tampering, and what the bucket is shown.

use std::sync::Arc;

use bytes::Bytes;
use futures::StreamExt;
use walgit_store::{
    DynStore, GetOptions, GetResult, ObjectStore, ObjectStoreExt, PutBody, PutMode, StoreError,
    memory::MemoryStore,
    sealed::{CHUNK, SealedStore, plain_len, sealed_len},
};

fn stores() -> (DynStore, DynStore) {
    let backing: DynStore = Arc::new(MemoryStore::new());
    let sealed: DynStore = Arc::new(SealedStore::new(backing.clone(), &[9u8; 32]));
    (backing, sealed)
}

fn data(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8).collect()
}

async fn all(store: &DynStore, key: &str) -> Vec<u8> {
    let (_, b) = store.get_bytes(key).await.unwrap().expect("present");
    b.to_vec()
}

async fn range(store: &DynStore, key: &str, r: std::ops::Range<u64>) -> Vec<u8> {
    let g = store
        .get(key, GetOptions { range: Some(r), ..Default::default() })
        .await
        .unwrap();
    g.bytes().await.unwrap().unwrap().1.to_vec()
}

#[test]
fn size_arithmetic_round_trips() {
    for plain in [0u64, 1, 15, 16, CHUNK as u64 - 1, CHUNK as u64, CHUNK as u64 + 1, 3 * CHUNK as u64, 3 * CHUNK as u64 + 5, 10_000_000] {
        assert_eq!(plain_len(sealed_len(plain)), Some(plain), "plain {plain}");
    }
    assert_eq!(plain_len(0), None);
    assert_eq!(plain_len(31), None);
    assert_eq!(plain_len(sealed_len(100) + 1), Some(101), "inside one chunk every size from 48 up is valid");
    assert_eq!(plain_len(sealed_len(CHUNK as u64) + 1), None, "just past a full chunk is a gap");
}

#[tokio::test]
async fn sizes_round_trip_around_chunk_boundaries() {
    let (_, s) = stores();
    for n in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 2 * CHUNK + 17, 5 * CHUNK] {
        let d = data(n);
        let meta = s.put_bytes(&format!("k/{n}"), Bytes::from(d.clone()), PutMode::Overwrite).await.unwrap();
        assert_eq!(meta.size, n as u64);
        assert_eq!(s.head(&format!("k/{n}")).await.unwrap().unwrap().size, n as u64);
        assert_eq!(all(&s, &format!("k/{n}")).await, d, "size {n}");
    }
}

#[tokio::test]
async fn range_reads_across_chunks_match_the_plaintext() {
    let (_, s) = stores();
    let n = 5 * CHUNK + 1234;
    let d = data(n);
    s.put_bytes("big", Bytes::from(d.clone()), PutMode::Overwrite).await.unwrap();
    let c = CHUNK as u64;
    let cases: Vec<(u64, u64)> = vec![
        (0, 1), (0, c), (0, c + 1), (c - 1, c + 1), (c, 2 * c), (c + 5, 3 * c - 5), (2 * c, 2 * c),
        (3 * c + 7, n as u64), (n as u64 - 1, n as u64), (n as u64 - 10, n as u64 + 500), (n as u64, n as u64 + 5), (0, n as u64),
    ];
    for (a, b) in cases {
        let want = &d[(a as usize).min(n)..(b as usize).min(n)];
        assert_eq!(range(&s, "big", a..b).await, want, "range {a}..{b}");
    }
}

#[tokio::test]
async fn the_bucket_sees_neither_names_nor_contents() {
    let (backing, s) = stores();
    let secret = b"TOP-SECRET-CONTENT-0123456789".repeat(10_000);
    s.put_bytes("repos/acme/payroll-app/wal/deadbeefdeadbeef.pack", Bytes::from(secret.clone()), PutMode::Overwrite)
        .await
        .unwrap();
    let mut seen = backing.list("", None);
    let mut count = 0;
    while let Some(m) = seen.next().await {
        let m = m.unwrap();
        count += 1;
        for word in ["repos", "acme", "payroll", "wal", "deadbeef", "pack"] {
            assert!(!m.key.contains(word), "bucket key {:?} shows {word:?}", m.key);
        }
        let raw = backing.get_bytes(&m.key).await.unwrap().unwrap().1;
        assert!(!raw.windows(12).any(|w| w == b"TOP-SECRET-C"), "plaintext in the bucket");
        assert_eq!(raw.len() as u64, sealed_len(secret.len() as u64));
    }
    assert_eq!(count, 1);
}

#[tokio::test]
async fn the_same_content_is_sealed_differently_every_time() {
    let (backing, s) = stores();
    s.put_bytes("a", Bytes::from_static(b"same"), PutMode::Overwrite).await.unwrap();
    let k = backing.list("", None).next().await.unwrap().unwrap().key;
    let first = backing.get_bytes(&k).await.unwrap().unwrap().1;
    s.put_bytes("a", Bytes::from_static(b"same"), PutMode::Overwrite).await.unwrap();
    let second = backing.get_bytes(&k).await.unwrap().unwrap().1;
    assert_ne!(first, second, "nonce prefix must be fresh per write");
}

#[tokio::test]
async fn flipping_a_bit_is_detected() {
    let (backing, s) = stores();
    s.put_bytes("obj", Bytes::from(data(3 * CHUNK)), PutMode::Overwrite).await.unwrap();
    let k = backing.list("", None).next().await.unwrap().unwrap().key;
    let (m, raw) = backing.get_bytes(&k).await.unwrap().unwrap();
    for at in [40usize, 5 * CHUNK / 2, raw.len() - 1] {
        let mut bad = raw.to_vec();
        bad[at] ^= 1;
        backing.put_bytes(&k, Bytes::from(bad), PutMode::Overwrite).await.unwrap();
        let r = s.get("obj", GetOptions::default()).await.unwrap().bytes().await;
        assert!(r.is_err(), "flip at {at} went unnoticed");
    }
    drop(m);
}

#[tokio::test]
async fn truncating_or_extending_is_detected() {
    let (backing, s) = stores();
    s.put_bytes("obj", Bytes::from(data(3 * CHUNK + 10)), PutMode::Overwrite).await.unwrap();
    let k = backing.list("", None).next().await.unwrap().unwrap().key;
    let raw = backing.get_bytes(&k).await.unwrap().unwrap().1;
    // drop the last (short) chunk: the size is still a valid sealed size, but the new last chunk was not sealed as last
    let cut = 32 + 3 * (CHUNK + 16);
    backing.put_bytes(&k, raw.slice(..cut), PutMode::Overwrite).await.unwrap();
    assert!(s.get("obj", GetOptions::default()).await.unwrap().bytes().await.is_err(), "truncation went unnoticed");
    // bytes appended after the end
    let mut longer = raw.to_vec();
    longer.extend_from_slice(&[0u8; 7]);
    backing.put_bytes(&k, Bytes::from(longer), PutMode::Overwrite).await.unwrap();
    let r = s.get("obj", GetOptions::default()).await;
    assert!(r.is_err() || r.unwrap().bytes().await.is_err(), "extension went unnoticed");
}

#[tokio::test]
async fn an_object_moved_to_another_name_does_not_open() {
    let (backing, s) = stores();
    s.put_bytes("one", Bytes::from(data(100)), PutMode::Overwrite).await.unwrap();
    s.put_bytes("two", Bytes::from(data(100)), PutMode::Overwrite).await.unwrap();
    let mut keys = Vec::new();
    let mut l = backing.list("", None);
    while let Some(m) = l.next().await {
        keys.push(m.unwrap().key);
    }
    let body0 = backing.get_bytes(&keys[0]).await.unwrap().unwrap().1;
    backing.put_bytes(&keys[1], body0, PutMode::Overwrite).await.unwrap();
    let results = [
        s.get("one", GetOptions::default()).await.unwrap().bytes().await.is_ok(),
        s.get("two", GetOptions::default()).await.unwrap().bytes().await.is_ok(),
    ];
    assert_eq!(results.iter().filter(|ok| **ok).count(), 1, "exactly the object under its own name may open: {results:?}");
}

#[tokio::test]
async fn a_different_key_cannot_read_anything() {
    let backing: DynStore = Arc::new(MemoryStore::new());
    let a: DynStore = Arc::new(SealedStore::new(backing.clone(), &[1u8; 32]));
    let b: DynStore = Arc::new(SealedStore::new(backing, &[2u8; 32]));
    a.put_bytes("x/y", Bytes::from_static(b"hello"), PutMode::Overwrite).await.unwrap();
    assert!(b.head("x/y").await.unwrap().is_none());
    assert_eq!(b.list("", None).count().await, 0, "another key must not even list the objects");
}

#[tokio::test]
async fn cas_and_conditional_get_work_on_ciphertext() {
    let (_, s) = stores();
    let m1 = s.put_bytes("manifest", Bytes::from_static(b"v1"), PutMode::Create).await.unwrap();
    assert!(matches!(
        s.put_bytes("manifest", Bytes::from_static(b"x"), PutMode::Create).await,
        Err(StoreError::PreconditionFailed { .. })
    ));
    let m2 = s.put_bytes("manifest", Bytes::from_static(b"v2"), PutMode::Update(m1.version.clone())).await.unwrap();
    assert!(matches!(
        s.put_bytes("manifest", Bytes::from_static(b"v3"), PutMode::Update(m1.version.clone())).await,
        Err(StoreError::PreconditionFailed { .. })
    ));
    assert!(s.get_if_changed("manifest", &m2.version).await.unwrap().is_none(), "unchanged must be a 304");
    let (_, b) = s.get_if_changed("manifest", &m1.version).await.unwrap().expect("changed");
    assert_eq!(&b[..], b"v2");
}

#[tokio::test]
async fn streamed_and_file_bodies_seal_like_byte_bodies() {
    let (_, s) = stores();
    let d = data(2 * CHUNK + 999);
    let pieces: Vec<Result<Bytes, StoreError>> = d.chunks(7000).map(|c| Ok(Bytes::copy_from_slice(c))).collect();
    let stream: walgit_store::ByteStream = Box::pin(futures::stream::iter(pieces));
    let meta = s
        .put("streamed", PutBody::Stream { len: d.len() as u64, stream }, Default::default())
        .await
        .unwrap();
    assert_eq!(meta.size, d.len() as u64);
    assert_eq!(all(&s, "streamed").await, d);
    let path = std::env::temp_dir().join(format!("sealed-test-{}", std::process::id()));
    std::fs::write(&path, &d).unwrap();
    s.put("file", PutBody::File(path.clone()), Default::default()).await.unwrap();
    std::fs::remove_file(path).ok();
    assert_eq!(all(&s, "file").await, d);
    assert_eq!(range(&s, "file", CHUNK as u64 - 3..CHUNK as u64 + 3).await, &d[CHUNK - 3..CHUNK + 3]);
}

#[tokio::test]
async fn a_short_stream_is_an_error_not_a_silent_truncation() {
    let (_, s) = stores();
    let stream: walgit_store::ByteStream = Box::pin(futures::stream::iter(vec![Ok(Bytes::from_static(b"abc"))]));
    let r = s.put("short", PutBody::Stream { len: 10, stream }, Default::default()).await;
    assert!(r.is_err());
}

#[tokio::test]
async fn listing_works_with_partial_prefixes_and_directories() {
    let (_, s) = stores();
    for k in ["repos/a/log/0001.pb", "repos/a/log/0002.pb", "repos/a/log/0010.pb", "repos/a/manifest.pb", "repos/b/manifest.pb", "other"] {
        s.put_bytes(k, Bytes::from_static(b"x"), PutMode::Overwrite).await.unwrap();
    }
    let keys = |p: &str, after: Option<&str>| {
        let mut l = s.list(p, after);
        async move {
            let mut v = Vec::new();
            while let Some(m) = l.next().await {
                v.push(m.unwrap().key);
            }
            v
        }
    };
    assert_eq!(keys("repos/a/log/", None).await, ["repos/a/log/0001.pb", "repos/a/log/0002.pb", "repos/a/log/0010.pb"]);
    assert_eq!(keys("repos/a/log/00", Some("repos/a/log/0001.pb")).await, ["repos/a/log/0002.pb", "repos/a/log/0010.pb"]);
    assert_eq!(keys("repos/", None).await.len(), 5);
    assert_eq!(keys("re", None).await.len(), 5);
    assert_eq!(keys("", None).await.len(), 6);
    assert_eq!(s.list_prefixes("repos/").await.unwrap(), ["repos/a/", "repos/b/"]);
    assert_eq!(s.list_prefixes("").await.unwrap(), ["repos/"], "`other` is an object, not a directory");
}

#[tokio::test]
async fn a_damaged_object_reports_an_error_and_a_missing_one_not_found() {
    let (_, s) = stores();
    assert!(matches!(s.get("nope", GetOptions::default()).await, Err(StoreError::NotFound { .. })));
    assert!(matches!(
        s.get("nope", GetOptions { range: Some(0..5), ..Default::default() }).await,
        Err(StoreError::NotFound { .. })
    ));
    let r = s.get("nope", GetOptions::default()).await;
    assert!(!matches!(r, Ok(GetResult::Object { .. })));
}
