//! Client-side encryption for any [`ObjectStore`].
//!
//! [`SealedStore`] sits between walgit and a bucket: everything walgit writes is encrypted with a key that never leaves
//! this process, and the bucket only ever sees ciphertext. It implements the same contract as every other backend
//! (versioned reads, CAS writes, range reads, listing), so walgit itself does not change.
//!
//! # Format
//!
//! * **Object names**: every `/`-separated segment is encrypted on its own with AES-256-SIV (deterministic, so the same
//!   name always maps to the same object and listings stay possible), with the plaintext path of its parent as associated
//!   data, and written as lowercase base32. The tree shape is kept; names, repository names and pack checksums are not
//!   visible. Sizes, the number of objects and write times still are.
//! * **Object bodies**: every object gets its own random 32-byte data key, wrapped by the [`KeyProvider`] (bound to the
//!   encrypted object name). A 96-byte header (`WGS1`, format version, 19 random bytes of nonce prefix, the key generation
//!   that wrapped the data key as u32, 4 reserved, the 64-byte wrapped data key) is followed by 64 KiB chunks, each
//!   sealed with XChaCha20-Poly1305 under the data key. The nonce is `prefix || chunk index (u32 BE) || last-chunk flag`
//!   and the associated data is the *encrypted object name and key generation*, so a chunk cannot be moved to another
//!   position, another object, or truncated off the end without detection. Fixed-size chunks make a plaintext byte range
//!   map to a ciphertext byte range, which keeps range reads cheap.
//! * **Versions** (`ETag`, generation) are the backend's own and are passed through, so compare-and-swap and conditional
//!   GET work on ciphertext exactly as on plaintext.
//! * **Keys** never enter this module: see [`crate::keys`]. With a remote key service the master keys do not even enter
//!   this process; one wrap or unwrap call per object is all the service sees of a body.
//!
//! # Not covered
//!
//! * Replaying an older, valid version of an object (rollback) is not detected here; it needs a counter inside the
//!   manifest.
//! * Names are keyed from the store's lowest key generation, so that generation's master key has to stay configured for
//!   as long as the store exists (retiring a generation re-protects bodies, not names).
//! * Signed URLs, edge redirects and server-side compose hand out or join raw bucket bytes, so they are not offered.

use std::{collections::HashMap, ops::Range, sync::Arc};

use bytes::{Bytes, BytesMut};
use chacha20poly1305::{
    KeyInit as _, XChaCha20Poly1305, XNonce,
    aead::{Aead, Payload},
};
use data_encoding::BASE32_NOPAD;
use futures::{StreamExt, stream};
use parking_lot::Mutex;

use crate::{
    BoxStream, ByteStream, DynStore, GetOptions, GetResult, ObjectMeta, ObjectStore, PutBody,
    PutOptions, Result, StoreError, util,
    keys::{DEK_LEN, KeyProvider, KeySet, LocalKeys, WRAPPED_LEN},
};

const MAGIC: &[u8; 4] = b"WGS1";
const VERSION: u8 = 2;
/// Plaintext bytes per sealed chunk.
pub const CHUNK: usize = 64 * 1024;
const TAG: usize = 16;
/// Fixed part of the header (magic, version, nonce prefix, generation, reserved).
const FIXED: usize = 32;
const HDR: usize = FIXED + WRAPPED_LEN;
const PREFIX: usize = 19;
/// Names are cached (they are deterministic); the cache is dropped when it grows past this.
const NAME_CACHE_MAX: usize = 1 << 16;

fn corrupt(what: &str) -> StoreError {
    StoreError::Other(anyhow::anyhow!("sealed object is damaged or not ours: {what}"))
}

fn n_chunks(plain: u64) -> u64 {
    plain.div_ceil(CHUNK as u64).max(1)
}

/// Size of the sealed object holding `plain` bytes.
#[must_use]
pub fn sealed_len(plain: u64) -> u64 {
    HDR as u64 + plain + TAG as u64 * n_chunks(plain)
}

/// Plaintext size of a sealed object of `cipher` bytes, or `None` if that size cannot be ours.
#[must_use]
pub fn plain_len(cipher: u64) -> Option<u64> {
    let body = cipher.checked_sub(HDR as u64)?;
    let n = body.div_ceil((CHUNK + TAG) as u64).max(1);
    let plain = body.checked_sub(TAG as u64 * n)?;
    (sealed_len(plain) == cipher).then_some(plain)
}

fn nonce(prefix: &[u8; PREFIX], index: u64, last: bool) -> Result<XNonce> {
    let index = u32::try_from(index).map_err(|_| corrupt("too many chunks"))?;
    let mut n = [0u8; 24];
    n[..PREFIX].copy_from_slice(prefix);
    n[PREFIX..PREFIX + 4].copy_from_slice(&index.to_be_bytes());
    n[23] = u8::from(last);
    Ok(*XNonce::from_slice(&n))
}

#[derive(Default)]
struct NameCache {
    /// (aad, plaintext) -> ciphertext, and the reverse
    enc: HashMap<(Vec<u8>, Vec<u8>), Vec<u8>>,
    dec: HashMap<(Vec<u8>, Vec<u8>), Vec<u8>>,
}

#[derive(Clone)]
pub struct SealedStore {
    inner: DynStore,
    keys: Arc<dyn KeyProvider>,
    names: Arc<Mutex<NameCache>>,
}

/// A parsed object header.
struct Header {
    prefix: [u8; PREFIX],
    generation: u32,
    wrapped: [u8; WRAPPED_LEN],
}

impl SealedStore {
    /// One master key held in this process (generation 1, store id `default`).
    #[must_use]
    pub fn new(inner: DynStore, master: &[u8; 32]) -> Self {
        Self::with_keys(inner, &KeySet::single(*master))
    }

    /// Several key generations held in this process (store id `default`): the highest wraps new data keys, all of them
    /// open older objects.
    #[must_use]
    pub fn with_keys(inner: DynStore, keys: &KeySet) -> Self {
        Self::with_provider(inner, Arc::new(LocalKeys::new("default", keys)))
    }

    /// Keys from any provider, local or a remote key service.
    #[must_use]
    pub fn with_provider(inner: DynStore, keys: Arc<dyn KeyProvider>) -> Self {
        SealedStore { inner, keys, names: Arc::new(Mutex::new(NameCache::default())) }
    }

    /// Read the key set (see [`KeySet`]) from the environment variable `var`; `store` names the store towards the keys
    /// (it is part of every key derivation, so two stores never share keys).
    pub fn from_env(inner: DynStore, var: &str, store: &str) -> anyhow::Result<Self> {
        let text = std::env::var(var).map_err(|_| anyhow::anyhow!("{var} is not set"))?;
        let keys = KeySet::parse(&text).map_err(|e| anyhow::anyhow!("{var}: {e}"))?;
        Ok(Self::with_provider(inner, Arc::new(LocalKeys::new(store, &keys))))
    }

    /// Which key generation wrapped the data key of `key`, read from its header (`None` if absent). Decrypts nothing.
    pub async fn key_version_of(&self, key: &str) -> Result<Option<u32>> {
        let ekey = self.enc_key(key).await?;
        match self
            .inner
            .get(&ekey, GetOptions { range: Some(0..HDR as u64), ..Default::default() })
            .await
        {
            Ok(r) => match r.bytes().await? {
                Some((_, h)) => Ok(Some(Self::parse_header(&h)?.generation)),
                None => Ok(None),
            },
            Err(e) if e.is_not_found() => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Rewrite `key` under the current generation if an older one wrapped its data key. Returns whether it was
    /// rewritten. The rewrite is a compare-and-swap against the version that was read, so a concurrent writer wins and
    /// this fails with `PreconditionFailed` (call again).
    pub async fn reseal(&self, key: &str) -> Result<bool> {
        let Some(have) = self.key_version_of(key).await? else {
            return Ok(false);
        };
        // the generation a new write would get: ask the provider by wrapping a throwaway key
        let current = {
            let w = self.keys.wrap(b"generation-probe", &[0u8; DEK_LEN]).await?;
            u32::from_be_bytes([w[0], w[1], w[2], w[3]])
        };
        if have == current {
            return Ok(false);
        }
        let Some((meta, plain)) = self.get(key, GetOptions::default()).await?.bytes().await? else {
            return Ok(false);
        };
        self.put(key, PutBody::Bytes(plain), PutOptions { mode: crate::PutMode::Update(meta.version), ..Default::default() })
            .await?;
        Ok(true)
    }

    // ---- names -------------------------------------------------------------------------------------------------

    fn b32(ct: &[u8]) -> String {
        BASE32_NOPAD.encode(ct).to_ascii_lowercase()
    }

    fn unb32(text: &str) -> Option<Vec<u8>> {
        BASE32_NOPAD.decode(text.to_ascii_uppercase().as_bytes()).ok()
    }

    /// Encrypt `(aad, plaintext)` names, asking the provider only for those not seen before.
    async fn enc_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Vec<u8>>> {
        let mut out: Vec<Option<Vec<u8>>> = {
            let c = self.names.lock();
            items.iter().map(|i| c.enc.get(i).cloned()).collect()
        };
        let missing: Vec<usize> = (0..items.len()).filter(|i| out[*i].is_none()).collect();
        if !missing.is_empty() {
            let asked: Vec<_> = missing.iter().map(|i| items[*i].clone()).collect();
            let got = self.keys.encrypt_names(&asked).await?;
            if got.len() != asked.len() {
                return Err(corrupt("key provider returned the wrong number of names"));
            }
            let mut c = self.names.lock();
            if c.enc.len() > NAME_CACHE_MAX {
                *c = NameCache::default();
            }
            for (i, ct) in missing.iter().zip(got) {
                c.dec.insert((items[*i].0.clone(), ct.clone()), items[*i].1.clone());
                c.enc.insert(items[*i].clone(), ct.clone());
                out[*i] = Some(ct);
            }
        }
        Ok(out.into_iter().map(Option::unwrap_or_default).collect())
    }

    async fn dec_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Option<Vec<u8>>>> {
        let mut out: Vec<Option<Vec<u8>>> = {
            let c = self.names.lock();
            items.iter().map(|i| c.dec.get(i).cloned()).collect()
        };
        let missing: Vec<usize> = (0..items.len()).filter(|i| out[*i].is_none()).collect();
        if !missing.is_empty() {
            let asked: Vec<_> = missing.iter().map(|i| items[*i].clone()).collect();
            let got = self.keys.decrypt_names(&asked).await?;
            if got.len() != asked.len() {
                return Err(corrupt("key provider returned the wrong number of names"));
            }
            let mut c = self.names.lock();
            if c.dec.len() > NAME_CACHE_MAX {
                *c = NameCache::default();
            }
            for (i, pt) in missing.iter().zip(got) {
                if let Some(pt) = pt {
                    c.enc.insert((items[*i].0.clone(), pt.clone()), items[*i].1.clone());
                    c.dec.insert(items[*i].clone(), pt.clone());
                    out[*i] = Some(pt);
                }
            }
        }
        Ok(out)
    }

    /// Encrypt a whole key (all its segments in one provider call).
    async fn enc_key(&self, key: &str) -> Result<String> {
        let mut items = Vec::new();
        let mut parent = String::new();
        for seg in key.split('/') {
            items.push((parent.clone().into_bytes(), seg.as_bytes().to_vec()));
            parent.push_str(seg);
            parent.push('/');
        }
        let cts = self.enc_names(&items).await?;
        Ok(cts.iter().map(|c| Self::b32(c)).collect::<Vec<_>>().join("/"))
    }

    /// `dir` is empty or ends in `/`.
    async fn enc_dir(&self, dir: &str) -> Result<String> {
        match dir.strip_suffix('/') {
            None => Ok(String::new()),
            Some(inner) => Ok(format!("{}/", self.enc_key(inner).await?)),
        }
    }

    /// Decrypt many encrypted keys, one provider call per path depth (a segment's parent must be known first).
    async fn dec_keys(&self, encs: &[String]) -> Result<Vec<Option<String>>> {
        let segs: Vec<Vec<&str>> = encs.iter().map(|e| e.split('/').collect()).collect();
        let mut plain: Vec<Option<String>> = vec![Some(String::new()); encs.len()];
        let depth = segs.iter().map(Vec::len).max().unwrap_or(0);
        for level in 0..depth {
            let mut idx = Vec::new();
            let mut items = Vec::new();
            for (i, s) in segs.iter().enumerate() {
                let (Some(done), Some(seg)) = (&plain[i], s.get(level)) else { continue };
                let Some(ct) = Self::unb32(seg) else {
                    plain[i] = None;
                    continue;
                };
                let parent = if level == 0 { String::new() } else { format!("{done}/") };
                idx.push(i);
                items.push((parent.into_bytes(), ct));
            }
            let got = self.dec_names(&items).await?;
            for (i, pt) in idx.into_iter().zip(got) {
                plain[i] = match (pt.and_then(|p| String::from_utf8(p).ok()), plain[i].take()) {
                    (Some(seg), Some(done)) if level == 0 => Some(seg).filter(|_| done.is_empty()),
                    (Some(seg), Some(done)) => Some(format!("{done}/{seg}")),
                    _ => None,
                };
            }
        }
        Ok(plain)
    }

    // ---- bodies ------------------------------------------------------------------------------------------------

    /// What every chunk of an object is bound to: its encrypted name and the key generation.
    fn aad(ekey: &str, generation: u32) -> Vec<u8> {
        let mut a = Vec::with_capacity(ekey.len() + 5);
        a.extend_from_slice(ekey.as_bytes());
        a.push(0);
        a.extend_from_slice(&generation.to_be_bytes());
        a
    }

    fn seal_chunk(cipher: &XChaCha20Poly1305, prefix: &[u8; PREFIX], index: u64, last: bool, aad: &[u8], plain: &[u8]) -> Result<Vec<u8>> {
        cipher
            .encrypt(&nonce(prefix, index, last)?, Payload { msg: plain, aad })
            .map_err(|_| StoreError::Other(anyhow::anyhow!("sealing a chunk failed")))
    }

    fn open_chunk(cipher: &XChaCha20Poly1305, prefix: &[u8; PREFIX], index: u64, last: bool, aad: &[u8], sealed: &[u8]) -> Result<Vec<u8>> {
        cipher
            .decrypt(&nonce(prefix, index, last)?, Payload { msg: sealed, aad })
            .map_err(|_| corrupt("a chunk did not authenticate"))
    }

    /// A fresh data key, wrapped by the provider for this object. Returns the cipher, the wrapped key and the
    /// generation that wrapped it.
    async fn new_dek(&self, ekey: &str) -> Result<(XChaCha20Poly1305, [u8; WRAPPED_LEN], u32)> {
        let dek: [u8; DEK_LEN] = rand::random();
        let wrapped = self.keys.wrap(ekey.as_bytes(), &dek).await?;
        let generation = u32::from_be_bytes([wrapped[0], wrapped[1], wrapped[2], wrapped[3]]);
        Ok((XChaCha20Poly1305::new(&dek.into()), wrapped, generation))
    }

    async fn open_dek(&self, ekey: &str, h: &Header) -> Result<XChaCha20Poly1305> {
        let dek = self.keys.unwrap(ekey.as_bytes(), &h.wrapped).await?;
        Ok(XChaCha20Poly1305::new(&dek.into()))
    }

    /// `WGS1 | format version | 19-byte nonce prefix | key generation (u32 BE) | 4 reserved | wrapped data key (64)`.
    fn header(prefix: &[u8; PREFIX], generation: u32, wrapped: &[u8; WRAPPED_LEN]) -> [u8; HDR] {
        let mut h = [0u8; HDR];
        h[..4].copy_from_slice(MAGIC);
        h[4] = VERSION;
        h[5..5 + PREFIX].copy_from_slice(prefix);
        h[24..28].copy_from_slice(&generation.to_be_bytes());
        h[FIXED..].copy_from_slice(wrapped);
        h
    }

    fn parse_header(h: &[u8]) -> Result<Header> {
        if h.len() < HDR || &h[..4] != MAGIC || h[4] != VERSION {
            return Err(corrupt("bad header"));
        }
        let mut prefix = [0u8; PREFIX];
        prefix.copy_from_slice(&h[5..5 + PREFIX]);
        let generation = u32::from_be_bytes([h[24], h[25], h[26], h[27]]);
        let mut wrapped = [0u8; WRAPPED_LEN];
        wrapped.copy_from_slice(&h[FIXED..HDR]);
        // the generation is stated twice (header field and inside the wrapped key); they must agree and be real
        if generation == 0 || wrapped[..4] != generation.to_be_bytes() {
            return Err(corrupt("key generation"));
        }
        Ok(Header { prefix, generation, wrapped })
    }

    async fn seal_bytes(&self, ekey: &str, plain: &[u8]) -> Result<Bytes> {
        let (cipher, wrapped, generation) = self.new_dek(ekey).await?;
        let aad = Self::aad(ekey, generation);
        let prefix: [u8; PREFIX] = rand::random();
        let n = n_chunks(plain.len() as u64);
        let mut out = Vec::with_capacity(usize::try_from(sealed_len(plain.len() as u64)).unwrap_or(0));
        out.extend_from_slice(&Self::header(&prefix, generation, &wrapped));
        for i in 0..n {
            let start = usize::try_from(i).unwrap_or(0) * CHUNK;
            let end = (start + CHUNK).min(plain.len());
            out.extend_from_slice(&Self::seal_chunk(&cipher, &prefix, i, i == n - 1, &aad, &plain[start..end])?);
        }
        Ok(Bytes::from(out))
    }

    async fn seal_stream(&self, ekey: &str, len: u64, inner: ByteStream) -> Result<ByteStream> {
        struct St {
            cipher: XChaCha20Poly1305,
            aad: Vec<u8>,
            inner: ByteStream,
            buf: BytesMut,
            prefix: [u8; PREFIX],
            header: Option<[u8; HDR]>,
            index: u64,
            consumed: u64,
            len: u64,
            done: bool,
        }
        let (cipher, wrapped, generation) = self.new_dek(ekey).await?;
        let prefix: [u8; PREFIX] = rand::random();
        let st = St {
            cipher,
            aad: Self::aad(ekey, generation),
            inner,
            buf: BytesMut::new(),
            prefix,
            header: Some(Self::header(&prefix, generation, &wrapped)),
            index: 0,
            consumed: 0,
            len,
            done: false,
        };
        Ok(Box::pin(stream::unfold(st, |mut st| async move {
            if st.done {
                return None;
            }
            if let Some(h) = st.header.take() {
                return Some((Ok(Bytes::copy_from_slice(&h)), st));
            }
            let target = usize::try_from((CHUNK as u64).min(st.len - st.consumed)).unwrap_or(CHUNK);
            while st.buf.len() < target {
                match st.inner.next().await {
                    Some(Ok(b)) => st.buf.extend_from_slice(&b),
                    Some(Err(e)) => {
                        st.done = true;
                        return Some((Err(e), st));
                    }
                    None => {
                        st.done = true;
                        return Some((Err(StoreError::Other(anyhow::anyhow!("body ended before its declared length"))), st));
                    }
                }
            }
            let chunk = st.buf.split_to(target);
            let last = st.consumed + target as u64 == st.len;
            let sealed = Self::seal_chunk(&st.cipher, &st.prefix, st.index, last, &st.aad, &chunk);
            st.index += 1;
            st.consumed += target as u64;
            if last {
                st.done = true;
                if !st.buf.is_empty() {
                    return Some((Err(StoreError::Other(anyhow::anyhow!("body is longer than its declared length"))), st));
                }
            }
            Some((sealed.map(Bytes::from), st))
        })))
    }

    fn open_stream(&self, ekey: String, cipher_size: u64, inner: ByteStream) -> ByteStream {
        struct St {
            me: SealedStore,
            ekey: String,
            opened: Option<(XChaCha20Poly1305, [u8; PREFIX], Vec<u8>)>,
            inner: ByteStream,
            buf: BytesMut,
            index: u64,
            n: u64,
            cipher_size: u64,
            done: bool,
        }
        let n = plain_len(cipher_size).map_or(0, n_chunks);
        let st = St { me: self.clone(), ekey, opened: None, inner, buf: BytesMut::new(), index: 0, n, cipher_size, done: false };
        Box::pin(stream::unfold(st, |mut st| async move {
            if st.done || st.index >= st.n {
                return None;
            }
            async fn fill(st: &mut St, want: usize) -> Result<()> {
                while st.buf.len() < want {
                    match st.inner.next().await {
                        Some(Ok(b)) => st.buf.extend_from_slice(&b),
                        Some(Err(e)) => return Err(e),
                        None => return Err(corrupt("object ended early")),
                    }
                }
                Ok(())
            }
            if st.opened.is_none() {
                let r = async {
                    fill(&mut st, HDR).await?;
                    let h = st.buf.split_to(HDR);
                    let header = SealedStore::parse_header(&h)?;
                    let cipher = st.me.open_dek(&st.ekey, &header).await?;
                    Ok::<_, StoreError>((cipher, header.prefix, SealedStore::aad(&st.ekey, header.generation)))
                }
                .await;
                match r {
                    Ok(o) => st.opened = Some(o),
                    Err(e) => {
                        st.done = true;
                        return Some((Err(e), st));
                    }
                }
            }
            let last = st.index == st.n - 1;
            let want = if last {
                usize::try_from(st.cipher_size - HDR as u64 - st.index * (CHUNK + TAG) as u64).unwrap_or(0)
            } else {
                CHUNK + TAG
            };
            let r = async {
                fill(&mut st, want).await?;
                let c = st.buf.split_to(want);
                let (cipher, prefix, aad) = st.opened.as_ref().ok_or_else(|| corrupt("no header"))?;
                SealedStore::open_chunk(cipher, prefix, st.index, last, aad, &c)
            }
            .await;
            st.index += 1;
            match r {
                Ok(pt) => Some((Ok(Bytes::from(pt)), st)),
                Err(e) => {
                    st.done = true;
                    Some((Err(e), st))
                }
            }
        }))
    }

    async fn get_range(&self, key: &str, ekey: &str, opts: GetOptions, range: Range<u64>) -> Result<GetResult> {
        if range.start > range.end {
            return Err(StoreError::InvalidArgument(format!("bad range {range:?}")));
        }
        let (c0, c1) = (range.start / CHUNK as u64, range.end.div_ceil(CHUNK as u64));
        let stride = (CHUNK + TAG) as u64;
        // chunk 0 comes with the header in one request; later chunks need the header fetched separately
        let from = if c0 == 0 { 0 } else { HDR as u64 + c0 * stride };
        let to = (HDR as u64 + c1.max(c0) * stride).max(from + 1).max(HDR as u64);
        let first = self
            .inner
            .get(ekey, GetOptions { range: Some(from..to), ..opts })
            .await?;
        let (meta, body) = match first {
            GetResult::NotModified { version } => return Ok(GetResult::NotModified { version }),
            GetResult::Object { meta, body } => (meta, body),
        };
        let total = plain_len(meta.size).ok_or_else(|| corrupt("size"))?;
        let out_meta = ObjectMeta { key: key.to_owned(), size: total, version: meta.version.clone() };
        let (start, end) = (range.start.min(total), range.end.min(total));
        if start >= end {
            return Ok(GetResult::Object { meta: out_meta, body: util::once(Bytes::new()) });
        }
        let raw = util::collect(body, 0).await?;
        let (header, data): (Bytes, Bytes) = if c0 == 0 {
            if raw.len() < HDR {
                return Err(corrupt("short header"));
            }
            (raw.slice(..HDR), raw.slice(HDR..))
        } else {
            let h = self
                .inner
                .get(ekey, GetOptions { range: Some(0..HDR as u64), if_match: Some(meta.version.clone()), ..Default::default() })
                .await?
                .bytes()
                .await?
                .ok_or_else(|| corrupt("header vanished"))?;
            (h.1, raw)
        };
        let header = Self::parse_header(&header)?;
        let cipher = self.open_dek(ekey, &header).await?;
        let aad = Self::aad(ekey, header.generation);
        let n = n_chunks(total);
        let last_chunk = end.div_ceil(CHUNK as u64).min(n);
        let mut plain = Vec::with_capacity(usize::try_from((last_chunk - c0) * CHUNK as u64).unwrap_or(0));
        let mut at = 0usize;
        for i in c0..last_chunk {
            let is_last = i == n - 1;
            let len = if is_last {
                usize::try_from(meta.size - HDR as u64 - i * stride).map_err(StoreError::other)?
            } else {
                CHUNK + TAG
            };
            let c = data.get(at..at + len).ok_or_else(|| corrupt("range response too short"))?;
            plain.extend_from_slice(&Self::open_chunk(&cipher, &header.prefix, i, is_last, &aad, c)?);
            at += len;
        }
        let skip = usize::try_from(start - c0 * CHUNK as u64).map_err(StoreError::other)?;
        let take = usize::try_from(end - start).map_err(StoreError::other)?;
        let slice = plain.get(skip..skip + take).ok_or_else(|| corrupt("range arithmetic"))?;
        Ok(GetResult::Object { meta: out_meta, body: util::once(Bytes::copy_from_slice(slice)) })
    }
}

#[async_trait::async_trait]
impl ObjectStore for SealedStore {
    fn backend(&self) -> &'static str {
        self.inner.backend()
    }

    async fn get(&self, key: &str, opts: GetOptions) -> Result<GetResult> {
        let ekey = self.enc_key(key).await?;
        if let Some(range) = opts.range.clone() {
            return self.get_range(key, &ekey, GetOptions { range: None, ..opts }, range).await;
        }
        match self.inner.get(&ekey, opts).await? {
            GetResult::NotModified { version } => Ok(GetResult::NotModified { version }),
            GetResult::Object { meta, body } => {
                let size = plain_len(meta.size).ok_or_else(|| corrupt("size"))?;
                Ok(GetResult::Object {
                    meta: ObjectMeta { key: key.to_owned(), size, version: meta.version },
                    body: self.open_stream(ekey, meta.size, body),
                })
            }
        }
    }

    async fn head(&self, key: &str) -> Result<Option<ObjectMeta>> {
        let Some(m) = self.inner.head(&self.enc_key(key).await?).await? else {
            return Ok(None);
        };
        let size = plain_len(m.size).ok_or_else(|| corrupt("size"))?;
        Ok(Some(ObjectMeta { key: key.to_owned(), size, version: m.version }))
    }

    async fn put(&self, key: &str, body: PutBody, opts: PutOptions) -> Result<ObjectMeta> {
        let ekey = self.enc_key(key).await?;
        let (plain, sealed) = match body {
            PutBody::Bytes(b) => (b.len() as u64, PutBody::Bytes(self.seal_bytes(&ekey, &b).await?)),
            PutBody::Stream { len, stream } => (
                len,
                PutBody::Stream { len: sealed_len(len), stream: self.seal_stream(&ekey, len, stream).await? },
            ),
            PutBody::File(path) => {
                let len = tokio::fs::metadata(&path).await.map_err(StoreError::other)?.len();
                (
                    len,
                    PutBody::Stream {
                        len: sealed_len(len),
                        stream: self.seal_stream(&ekey, len, util::file_stream(path, None, 1 << 20)).await?,
                    },
                )
            }
        };
        let m = self.inner.put(&ekey, sealed, opts).await?;
        Ok(ObjectMeta { key: key.to_owned(), size: plain, version: m.version })
    }

    async fn delete(&self, key: &str, if_version: Option<crate::Version>) -> Result<()> {
        self.inner.delete(&self.enc_key(key).await?, if_version).await
    }

    fn list(&self, prefix: &str, start_after: Option<&str>) -> BoxStream<'static, Result<ObjectMeta>> {
        let me = self.clone();
        let prefix = prefix.to_owned();
        let after = start_after.map(str::to_owned);
        let collect = async move {
            let dir = prefix.rfind('/').map_or("", |i| &prefix[..=i]);
            let edir = me.enc_dir(dir).await?;
            let mut s = me.inner.list(&edir, None);
            let mut metas = Vec::new();
            while let Some(m) = s.next().await {
                metas.push(m?);
            }
            let names: Vec<String> = metas.iter().map(|m| m.key.clone()).collect();
            let keys = me.dec_keys(&names).await?;
            let mut out = Vec::new();
            for (m, key) in metas.into_iter().zip(keys) {
                let Some(key) = key else { continue };
                if !key.starts_with(&prefix) || after.as_deref().is_some_and(|a| key.as_str() <= a) {
                    continue;
                }
                let Some(size) = plain_len(m.size) else { continue };
                out.push(ObjectMeta { key, size, version: m.version });
            }
            out.sort_by(|a, b| a.key.cmp(&b.key));
            Ok::<_, StoreError>(out)
        };
        Box::pin(stream::once(collect).flat_map(|r| match r {
            Ok(v) => stream::iter(v.into_iter().map(Ok)).boxed(),
            Err(e) => stream::once(async move { Err(e) }).boxed(),
        }))
    }

    async fn list_prefixes(&self, prefix: &str) -> Result<Vec<String>> {
        let edir = self.enc_dir(prefix).await?;
        let mut items = Vec::new();
        for g in self.inner.list_prefixes(&edir).await? {
            let Some(rest) = g.strip_prefix(&edir) else { continue };
            if let Some(ct) = Self::unb32(rest.trim_end_matches('/')) {
                items.push((prefix.as_bytes().to_vec(), ct));
            }
        }
        let mut out = Vec::new();
        for seg in self.dec_names(&items).await?.into_iter().flatten() {
            if let Ok(seg) = String::from_utf8(seg) {
                out.push(format!("{prefix}{seg}/"));
            }
        }
        out.sort();
        Ok(out)
    }
}
