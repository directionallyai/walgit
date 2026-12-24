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
//!   data, and written as lowercase base32. The tree shape is kept, names, repository names and pack checksums are not
//!   visible. Sizes, the number of objects and write times still are.
//! * **Object bodies**: a 32-byte header (`WGS1`, format version, 19 random bytes of nonce prefix, the key generation
//!   that sealed it as u32, 4 reserved) followed by
//!   64 KiB chunks, each sealed with XChaCha20-Poly1305. The nonce is `prefix || chunk index (u32 BE) || last-chunk flag`
//!   and the associated data is the *encrypted object name and key generation*, so a chunk cannot be moved to another position, another
//!   object, or truncated off the end without detection. Fixed-size chunks make a plaintext byte range map to a ciphertext
//!   byte range, which keeps range reads cheap.
//! * **Versions** (`ETag`, generation) are the backend's own and are passed through, so compare-and-swap and conditional
//!   GET work on ciphertext exactly as on plaintext.
//!
//! # Not covered
//!
//! * Replaying an older, valid version of an object (rollback) is not detected here; it needs a counter inside the
//!   manifest.
//! * Names use one secret for the life of the store (see [`name_secret`]), so retiring a key generation re-protects
//!   bodies, not names.
//! * Signed URLs, edge redirects and server-side compose hand out or join raw bucket bytes, so they are not offered.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use aes_siv::{KeyInit as _, aead::generic_array::GenericArray as SivArray, siv::Aes256Siv};
use bytes::{Bytes, BytesMut};
use chacha20poly1305::{
    XChaCha20Poly1305, XNonce,
    aead::{Aead, Payload},
};
use data_encoding::BASE32_NOPAD;
use futures::{StreamExt, stream};
use hkdf::Hkdf;
use sha2::Sha256;

use crate::{
    BoxStream, ByteStream, DynStore, GetOptions, GetResult, ObjectMeta, ObjectStore, PutBody,
    PutOptions, Result, StoreError, util,
};

const MAGIC: &[u8; 4] = b"WGS1";
const VERSION: u8 = 1;
/// Plaintext bytes per sealed chunk.
pub const CHUNK: usize = 64 * 1024;
const TAG: usize = 16;
const HDR: usize = 32;
const PREFIX: usize = 19;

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

struct Keys {
    /// One data key per generation; objects record the generation that sealed them.
    data: BTreeMap<u32, XChaCha20Poly1305>,
    /// Generation used for new writes (the highest configured).
    current: u32,
    name: [u8; 64],
}

fn hkdf(master: &[u8; 32], info: &[u8], out: &mut [u8]) {
    let hk = Hkdf::<Sha256>::new(Some(b"walgit-sealed-v1"), master);
    #[allow(clippy::expect_used)]
    hk.expand(info, out).expect("hkdf output length is valid");
}

/// The 64-byte secret that keys object *names*, derived from a generation's master key. Names must stay stable across
/// key rotation (a name is looked up by recomputing it), so they use one secret for the life of the store. An operator
/// who wants to retire the oldest master key after resealing can keep just this derived secret (`names:<128 hex>`).
#[must_use]
pub fn name_secret(master: &[u8; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    hkdf(master, b"names", &mut out);
    out
}

/// The set of keys a [`SealedStore`] works with.
///
/// Text form (what the config's environment variable holds): either 64 hex characters (a single key, generation 1), or a
/// comma-separated list `1:<64 hex>,2:<64 hex>` of generations, optionally followed by `names:<128 hex>`. The highest
/// generation seals new writes, every listed generation can open what it sealed. Without `names:` the name secret comes
/// from the lowest listed generation.
#[derive(Clone)]
pub struct KeySet {
    pub generations: BTreeMap<u32, [u8; 32]>,
    pub names: Option<[u8; 64]>,
}

impl KeySet {
    /// A single key, generation 1.
    #[must_use]
    pub fn single(master: [u8; 32]) -> Self {
        KeySet { generations: BTreeMap::from([(1, master)]), names: None }
    }

    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let text = text.trim();
        if !text.contains(':') {
            let raw = hex::decode(text).map_err(|_| anyhow::anyhow!("a bare key must be 64 hex characters"))?;
            let key: [u8; 32] = raw.try_into().map_err(|_| anyhow::anyhow!("a bare key must be 64 hex characters (32 bytes)"))?;
            return Ok(Self::single(key));
        }
        let mut generations = BTreeMap::new();
        let mut names = None;
        for part in text.split(',') {
            let (label, value) = part
                .trim()
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("expected `<generation>:<hex>` or `names:<hex>`, got {part:?}"))?;
            let raw = hex::decode(value.trim()).map_err(|_| anyhow::anyhow!("{label}: value is not hex"))?;
            if label.trim() == "names" {
                names = Some(
                    <[u8; 64]>::try_from(raw).map_err(|_| anyhow::anyhow!("names: must be 128 hex characters (64 bytes)"))?,
                );
                continue;
            }
            let version: u32 = label
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("generation {label:?} is not a number"))?;
            if version == 0 {
                anyhow::bail!("generation 0 is reserved");
            }
            let key = <[u8; 32]>::try_from(raw).map_err(|_| anyhow::anyhow!("generation {version}: key must be 64 hex characters (32 bytes)"))?;
            if generations.insert(version, key).is_some() {
                anyhow::bail!("generation {version} is listed twice");
            }
        }
        if generations.is_empty() {
            anyhow::bail!("no key generation listed");
        }
        Ok(KeySet { generations, names })
    }
}

/// An [`ObjectStore`] that encrypts everything before it reaches `inner`.
#[derive(Clone)]
pub struct SealedStore {
    inner: DynStore,
    keys: Arc<Keys>,
}

impl SealedStore {
    /// Derive the data and name keys from a 32-byte master key.
    ///
    /// # Panics
    /// Never in practice: the HKDF output lengths are fixed and valid.
    #[must_use]
    pub fn new(inner: DynStore, master: &[u8; 32]) -> Self {
        Self::with_keys(inner, &KeySet::single(*master))
    }

    /// Several key generations: the highest seals new writes, all of them open old objects.
    ///
    /// # Panics
    /// If `keys` lists no generation (a [`KeySet`] from [`KeySet::parse`] always lists one).
    #[must_use]
    pub fn with_keys(inner: DynStore, keys: &KeySet) -> Self {
        #[allow(clippy::expect_used)]
        let current = *keys.generations.keys().next_back().expect("at least one generation");
        let data = keys
            .generations
            .iter()
            .map(|(v, master)| {
                let mut k = [0u8; 32];
                hkdf(master, b"data", &mut k);
                (*v, XChaCha20Poly1305::new(&k.into()))
            })
            .collect();
        #[allow(clippy::expect_used)]
        let name = keys
            .names
            .unwrap_or_else(|| name_secret(keys.generations.values().next().expect("at least one generation")));
        SealedStore { inner, keys: Arc::new(Keys { data, current, name }) }
    }

    /// Read the key set (see [`KeySet`]) from the environment variable `var`.
    pub fn from_env(inner: DynStore, var: &str) -> anyhow::Result<Self> {
        let text = std::env::var(var).map_err(|_| anyhow::anyhow!("{var} is not set"))?;
        let keys = KeySet::parse(&text).map_err(|e| anyhow::anyhow!("{var}: {e}"))?;
        Ok(Self::with_keys(inner, &keys))
    }

    /// The key generation that seals new writes.
    #[must_use]
    pub fn current_generation(&self) -> u32 {
        self.keys.current
    }

    /// Which key generation sealed `key`, read from its header (`None` if absent). Does not decrypt anything.
    pub async fn key_version_of(&self, key: &str) -> Result<Option<u32>> {
        let ekey = self.enc_key(key);
        match self
            .inner
            .get(&ekey, GetOptions { range: Some(0..HDR as u64), ..Default::default() })
            .await
        {
            Ok(r) => match r.bytes().await? {
                Some((_, h)) => Ok(Some(Self::parse_header(&h)?.1)),
                None => Ok(None),
            },
            Err(e) if e.is_not_found() => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Rewrite `key` under the current generation if an older one sealed it. Returns whether it was rewritten.
    ///
    /// The rewrite is a compare-and-swap against the version that was read, so a concurrent writer wins and this fails
    /// with `PreconditionFailed` (call again). Until every object is resealed, keep the older generations configured.
    pub async fn reseal(&self, key: &str) -> Result<bool> {
        let Some(have) = self.key_version_of(key).await? else {
            return Ok(false);
        };
        if have == self.keys.current {
            return Ok(false);
        }
        let Some((meta, plain)) = self.get_bytes_for_reseal(key).await? else {
            return Ok(false);
        };
        self.put(key, PutBody::Bytes(plain), PutOptions { mode: crate::PutMode::Update(meta.version), ..Default::default() })
            .await?;
        Ok(true)
    }

    async fn get_bytes_for_reseal(&self, key: &str) -> Result<Option<(ObjectMeta, Bytes)>> {
        self.get(key, GetOptions::default()).await?.bytes().await
    }

    // ---- names -------------------------------------------------------------------------------------------------

    fn siv(&self) -> Aes256Siv {
        Aes256Siv::new(SivArray::from_slice(&self.keys.name))
    }

    fn enc_seg(&self, parent: &str, seg: &str) -> String {
        let ct = self
            .siv()
            .encrypt([parent.as_bytes()], seg.as_bytes())
            .unwrap_or_default();
        BASE32_NOPAD.encode(&ct).to_ascii_lowercase()
    }

    fn dec_seg(&self, parent: &str, enc: &str) -> Option<String> {
        let raw = BASE32_NOPAD.decode(enc.to_ascii_uppercase().as_bytes()).ok()?;
        let pt = self.siv().decrypt([parent.as_bytes()], &raw).ok()?;
        String::from_utf8(pt).ok()
    }

    fn enc_key(&self, key: &str) -> String {
        let mut out = String::with_capacity(key.len() * 3);
        let mut parent = String::new();
        for (i, seg) in key.split('/').enumerate() {
            if i > 0 {
                out.push('/');
            }
            out.push_str(&self.enc_seg(&parent, seg));
            parent.push_str(seg);
            parent.push('/');
        }
        out
    }

    /// `dir` is empty or ends in `/`.
    fn enc_dir(&self, dir: &str) -> String {
        match dir.strip_suffix('/') {
            None => String::new(),
            Some(inner) => format!("{}/", self.enc_key(inner)),
        }
    }

    fn dec_key(&self, enc: &str) -> Option<String> {
        let mut out = String::new();
        let mut parent = String::new();
        for (i, seg) in enc.split('/').enumerate() {
            if i > 0 {
                out.push('/');
            }
            let plain = self.dec_seg(&parent, seg)?;
            out.push_str(&plain);
            parent.push_str(&plain);
            parent.push('/');
        }
        Some(out)
    }

    // ---- bodies ------------------------------------------------------------------------------------------------

    fn cipher_for(&self, generation: u32) -> Result<&XChaCha20Poly1305> {
        self.keys
            .data
            .get(&generation)
            .ok_or_else(|| StoreError::Other(anyhow::anyhow!("object was sealed with key generation {generation}, which is not configured")))
    }

    /// What every chunk of an object is bound to: its encrypted name and the key generation.
    fn aad(ekey: &str, generation: u32) -> Vec<u8> {
        let mut a = Vec::with_capacity(ekey.len() + 5);
        a.extend_from_slice(ekey.as_bytes());
        a.push(0);
        a.extend_from_slice(&generation.to_be_bytes());
        a
    }

    fn seal_chunk(&self, generation: u32, prefix: &[u8; PREFIX], index: u64, last: bool, aad: &[u8], plain: &[u8]) -> Result<Vec<u8>> {
        self.cipher_for(generation)?
            .encrypt(&nonce(prefix, index, last)?, Payload { msg: plain, aad })
            .map_err(|_| StoreError::Other(anyhow::anyhow!("sealing a chunk failed")))
    }

    fn open_chunk(&self, generation: u32, prefix: &[u8; PREFIX], index: u64, last: bool, aad: &[u8], cipher: &[u8]) -> Result<Vec<u8>> {
        self.cipher_for(generation)?
            .decrypt(&nonce(prefix, index, last)?, Payload { msg: cipher, aad })
            .map_err(|_| corrupt("a chunk did not authenticate"))
    }

    /// `WGS1 | format version | 19-byte nonce prefix | key generation (u32 BE) | 4 reserved`.
    fn header(prefix: &[u8; PREFIX], generation: u32) -> [u8; HDR] {
        let mut h = [0u8; HDR];
        h[..4].copy_from_slice(MAGIC);
        h[4] = VERSION;
        h[5..5 + PREFIX].copy_from_slice(prefix);
        h[24..28].copy_from_slice(&generation.to_be_bytes());
        h
    }

    fn parse_header(h: &[u8]) -> Result<([u8; PREFIX], u32)> {
        if h.len() < HDR || &h[..4] != MAGIC || h[4] != VERSION {
            return Err(corrupt("bad header"));
        }
        let mut prefix = [0u8; PREFIX];
        prefix.copy_from_slice(&h[5..5 + PREFIX]);
        let generation = u32::from_be_bytes([h[24], h[25], h[26], h[27]]);
        // objects written before generations existed carry zeros here: they were sealed with generation 1
        Ok((prefix, if generation == 0 { 1 } else { generation }))
    }

    fn seal_bytes(&self, ekey: &str, plain: &[u8]) -> Result<Bytes> {
        let generation = self.keys.current;
        let aad = Self::aad(ekey, generation);
        let prefix: [u8; PREFIX] = rand::random();
        let n = n_chunks(plain.len() as u64);
        let mut out = Vec::with_capacity(usize::try_from(sealed_len(plain.len() as u64)).unwrap_or(0));
        out.extend_from_slice(&Self::header(&prefix, generation));
        for i in 0..n {
            let start = usize::try_from(i).unwrap_or(0) * CHUNK;
            let end = (start + CHUNK).min(plain.len());
            out.extend_from_slice(&self.seal_chunk(generation, &prefix, i, i == n - 1, &aad, &plain[start..end])?);
        }
        Ok(Bytes::from(out))
    }

    fn seal_stream(&self, ekey: &str, len: u64, inner: ByteStream) -> ByteStream {
        struct St {
            me: SealedStore,
            generation: u32,
            aad: Vec<u8>,
            inner: ByteStream,
            buf: BytesMut,
            prefix: [u8; PREFIX],
            header_sent: bool,
            index: u64,
            consumed: u64,
            len: u64,
            done: bool,
        }
        let generation = self.keys.current;
        let st = St {
            me: self.clone(),
            generation,
            aad: Self::aad(ekey, generation),
            inner,
            buf: BytesMut::new(),
            prefix: rand::random(),
            header_sent: false,
            index: 0,
            consumed: 0,
            len,
            done: false,
        };
        Box::pin(stream::unfold(st, |mut st| async move {
            if st.done {
                return None;
            }
            if !st.header_sent {
                st.header_sent = true;
                return Some((Ok(Bytes::copy_from_slice(&Self::header(&st.prefix, st.generation))), st));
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
            let sealed = st.me.seal_chunk(st.generation, &st.prefix, st.index, last, &st.aad, &chunk);
            st.index += 1;
            st.consumed += target as u64;
            if last {
                st.done = true;
                if !st.buf.is_empty() {
                    return Some((Err(StoreError::Other(anyhow::anyhow!("body is longer than its declared length"))), st));
                }
            }
            Some((sealed.map(Bytes::from), st))
        }))
    }

    fn open_stream(&self, ekey: String, cipher_size: u64, inner: ByteStream) -> ByteStream {
        struct St {
            me: SealedStore,
            ekey: String,
            generation: u32,
            aad: Vec<u8>,
            inner: ByteStream,
            buf: BytesMut,
            prefix: Option<[u8; PREFIX]>,
            index: u64,
            n: u64,
            cipher_size: u64,
            done: bool,
        }
        let n = plain_len(cipher_size).map_or(0, n_chunks);
        let st = St { me: self.clone(), ekey, generation: 0, aad: Vec::new(), inner, buf: BytesMut::new(), prefix: None, index: 0, n, cipher_size, done: false };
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
            if st.prefix.is_none() {
                let r = async {
                    fill(&mut st, HDR).await?;
                    let h = st.buf.split_to(HDR);
                    Self::parse_header(&h)
                }
                .await;
                match r {
                    Ok((p, generation)) => {
                        st.prefix = Some(p);
                        st.generation = generation;
                        st.aad = Self::aad(&st.ekey, generation);
                    }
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
                let prefix = st.prefix.ok_or_else(|| corrupt("no header"))?;
                st.me.open_chunk(st.generation, &prefix, st.index, last, &st.aad, &c)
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
        let (prefix, generation) = Self::parse_header(&header)?;
        let aad = Self::aad(ekey, generation);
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
            plain.extend_from_slice(&self.open_chunk(generation, &prefix, i, is_last, &aad, c)?);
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
        let ekey = self.enc_key(key);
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
        let Some(m) = self.inner.head(&self.enc_key(key)).await? else {
            return Ok(None);
        };
        let size = plain_len(m.size).ok_or_else(|| corrupt("size"))?;
        Ok(Some(ObjectMeta { key: key.to_owned(), size, version: m.version }))
    }

    async fn put(&self, key: &str, body: PutBody, opts: PutOptions) -> Result<ObjectMeta> {
        let ekey = self.enc_key(key);
        let (plain, sealed) = match body {
            PutBody::Bytes(b) => (b.len() as u64, PutBody::Bytes(self.seal_bytes(&ekey, &b)?)),
            PutBody::Stream { len, stream } => (
                len,
                PutBody::Stream { len: sealed_len(len), stream: self.seal_stream(&ekey, len, stream) },
            ),
            PutBody::File(path) => {
                let len = tokio::fs::metadata(&path).await.map_err(StoreError::other)?.len();
                (
                    len,
                    PutBody::Stream {
                        len: sealed_len(len),
                        stream: self.seal_stream(&ekey, len, util::file_stream(path, None, 1 << 20)),
                    },
                )
            }
        };
        let m = self.inner.put(&ekey, sealed, opts).await?;
        Ok(ObjectMeta { key: key.to_owned(), size: plain, version: m.version })
    }

    async fn delete(&self, key: &str, if_version: Option<crate::Version>) -> Result<()> {
        self.inner.delete(&self.enc_key(key), if_version).await
    }

    fn list(&self, prefix: &str, start_after: Option<&str>) -> BoxStream<'static, Result<ObjectMeta>> {
        let me = self.clone();
        let prefix = prefix.to_owned();
        let after = start_after.map(str::to_owned);
        let collect = async move {
            let dir = prefix.rfind('/').map_or("", |i| &prefix[..=i]);
            let edir = me.enc_dir(dir);
            let mut s = me.inner.list(&edir, None);
            let mut out = Vec::new();
            while let Some(m) = s.next().await {
                let m = m?;
                let Some(key) = me.dec_key(&m.key) else { continue };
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
        let edir = self.enc_dir(prefix);
        let mut out = Vec::new();
        for g in self.inner.list_prefixes(&edir).await? {
            let Some(rest) = g.strip_prefix(&edir) else { continue };
            if let Some(seg) = self.dec_seg(prefix, rest.trim_end_matches('/')) {
                out.push(format!("{prefix}{seg}/"));
            }
        }
        out.sort();
        Ok(out)
    }
}
