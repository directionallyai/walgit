//! Where the keys of a [`crate::sealed::SealedStore`] live.
//!
//! The sealed store never touches a master key itself. It makes a random data key for every object, encrypts the
//! object with it, and asks a [`KeyProvider`] to **wrap** that small data key (bound to the object's encrypted name)
//! and to encrypt object *names*. Two providers exist and speak the same formats, so objects written through one open
//! through the other:
//!
//! * [`LocalKeys`]: master keys held in this process (read from an environment variable).
//! * [`RemoteKeys`] (feature `keysvc`): an HTTP key service, for example the one unkernel-rs serves to a guest at
//!   `http://169.254.169.254`. The master keys stay on the host and never enter this process.
//!
//! Formats (identical in both, and in unkernel-rs `keysvc.rs`):
//! * wrapped key = `generation (u32 BE) | nonce (12) | AES-256-GCM(dek) (32 + 16)` = 64 bytes. The wrapping key is
//!   `HKDF-SHA256(master of that generation, salt "unkernel-keysvc-v1", info "wrap|<store>")`; the associated data is
//!   `len(store) u32 BE | store | generation u32 BE | caller aad`.
//! * name = AES-256-SIV with key `HKDF-SHA256(master of the LOWEST generation, same salt, info "names|<store>", 64)`
//!   and the caller's aad (the plaintext path of the parent). Names stay put when newer generations are added.

use std::collections::BTreeMap;

use aes_gcm::{Aes256Gcm, KeyInit as _, Nonce, aead::Aead as _, aead::Payload};
use aes_siv::{aead::generic_array::GenericArray, siv::Aes256Siv};
use hkdf::Hkdf;
use sha2::Sha256;

use crate::{Result, StoreError};

pub const DEK_LEN: usize = 32;
pub const WRAPPED_LEN: usize = 4 + 12 + DEK_LEN + 16;
const SALT: &[u8] = b"unkernel-keysvc-v1";

/// Wraps data keys and encrypts object names. All calls may fail (a remote service can be down or refuse).
#[async_trait::async_trait]
pub trait KeyProvider: Send + Sync {
    /// Wrap `dek` with the newest key generation. `aad` is the encrypted object name.
    async fn wrap(&self, aad: &[u8], dek: &[u8; DEK_LEN]) -> Result<[u8; WRAPPED_LEN]>;
    async fn unwrap(&self, aad: &[u8], wrapped: &[u8; WRAPPED_LEN]) -> Result<[u8; DEK_LEN]>;
    /// Deterministically encrypt names: `(aad, plaintext)` pairs, in order.
    async fn encrypt_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Vec<u8>>>;
    /// `(aad, ciphertext)` pairs; `None` where a name does not authenticate.
    async fn decrypt_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Option<Vec<u8>>>>;
}

fn hkdf(master: &[u8; 32], info: &[u8], out: &mut [u8]) {
    #[allow(clippy::expect_used)]
    Hkdf::<Sha256>::new(Some(SALT), master)
        .expand(info, out)
        .expect("hkdf output length is valid");
}

/// The master keys of one store: a 32-byte key per generation. The highest generation wraps new data keys.
#[derive(Clone)]
pub struct KeySet {
    pub generations: BTreeMap<u32, [u8; 32]>,
}

impl KeySet {
    #[must_use]
    pub fn single(master: [u8; 32]) -> Self {
        KeySet { generations: BTreeMap::from([(1, master)]) }
    }

    /// `64 hex` (one key, generation 1) or `1:<64 hex>,2:<64 hex>`.
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let text = text.trim();
        let key_of = |hex_text: &str, what: &str| -> anyhow::Result<[u8; 32]> {
            let raw = hex::decode(hex_text.trim()).map_err(|_| anyhow::anyhow!("{what}: not hex"))?;
            raw.try_into().map_err(|_| anyhow::anyhow!("{what}: a key is 64 hex characters (32 bytes)"))
        };
        if !text.contains(':') {
            return Ok(Self::single(key_of(text, "key")?));
        }
        let mut generations = BTreeMap::new();
        for part in text.split(',') {
            let (label, value) = part
                .trim()
                .split_once(':')
                .ok_or_else(|| anyhow::anyhow!("expected `<generation>:<hex>`, got {part:?}"))?;
            let version: u32 = label
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("generation {label:?} is not a number"))?;
            if version == 0 {
                anyhow::bail!("generation 0 is reserved");
            }
            if generations.insert(version, key_of(value, &format!("generation {version}"))?).is_some() {
                anyhow::bail!("generation {version} is listed twice");
            }
        }
        if generations.is_empty() {
            anyhow::bail!("no key generation listed");
        }
        Ok(KeySet { generations })
    }
}

/// Master keys in this process.
pub struct LocalKeys {
    store: String,
    wrap: BTreeMap<u32, Aes256Gcm>,
    current: u32,
    names: [u8; 64],
}

impl LocalKeys {
    /// # Panics
    /// If `keys` lists no generation (a [`KeySet`] from [`KeySet::parse`] always lists one).
    #[must_use]
    pub fn new(store: &str, keys: &KeySet) -> Self {
        let info = format!("wrap|{store}");
        let wrap = keys
            .generations
            .iter()
            .map(|(g, master)| {
                let mut k = [0u8; 32];
                hkdf(master, info.as_bytes(), &mut k);
                (*g, Aes256Gcm::new(&k.into()))
            })
            .collect();
        #[allow(clippy::expect_used)]
        let lowest = keys.generations.values().next().expect("at least one generation");
        let mut names = [0u8; 64];
        hkdf(lowest, format!("names|{store}").as_bytes(), &mut names);
        #[allow(clippy::expect_used)]
        let current = *keys.generations.keys().next_back().expect("at least one generation");
        LocalKeys { store: store.to_owned(), wrap, current, names }
    }

    /// The generation that wraps new data keys.
    #[must_use]
    pub fn current_generation(&self) -> u32 {
        self.current
    }

    fn gcm_aad(&self, generation: u32, aad: &[u8]) -> Vec<u8> {
        let mut a = Vec::with_capacity(self.store.len() + aad.len() + 8);
        a.extend_from_slice(&u32::try_from(self.store.len()).unwrap_or(u32::MAX).to_be_bytes());
        a.extend_from_slice(self.store.as_bytes());
        a.extend_from_slice(&generation.to_be_bytes());
        a.extend_from_slice(aad);
        a
    }

    fn siv(&self) -> Aes256Siv {
        use aes_siv::KeyInit as _;
        Aes256Siv::new(GenericArray::from_slice(&self.names))
    }
}

#[async_trait::async_trait]
impl KeyProvider for LocalKeys {
    async fn wrap(&self, aad: &[u8], dek: &[u8; DEK_LEN]) -> Result<[u8; WRAPPED_LEN]> {
        let cipher = self.wrap.get(&self.current).ok_or_else(|| StoreError::other(anyhow::anyhow!("no key")))?;
        let nonce: [u8; 12] = rand::random();
        let sealed = cipher
            .encrypt(Nonce::from_slice(&nonce), Payload { msg: dek, aad: &self.gcm_aad(self.current, aad) })
            .map_err(|_| StoreError::other(anyhow::anyhow!("wrapping a data key failed")))?;
        let mut out = [0u8; WRAPPED_LEN];
        out[..4].copy_from_slice(&self.current.to_be_bytes());
        out[4..16].copy_from_slice(&nonce);
        out[16..].copy_from_slice(&sealed);
        Ok(out)
    }

    async fn unwrap(&self, aad: &[u8], wrapped: &[u8; WRAPPED_LEN]) -> Result<[u8; DEK_LEN]> {
        let generation = u32::from_be_bytes([wrapped[0], wrapped[1], wrapped[2], wrapped[3]]);
        let Some(cipher) = self.wrap.get(&generation) else {
            return Err(StoreError::other(anyhow::anyhow!(
                "object was sealed with key generation {generation}, which is not configured"
            )));
        };
        let dek = cipher
            .decrypt(Nonce::from_slice(&wrapped[4..16]), Payload { msg: &wrapped[16..], aad: &self.gcm_aad(generation, aad) })
            .map_err(|_| StoreError::other(anyhow::anyhow!("a wrapped key did not authenticate")))?;
        dek.try_into().map_err(|_| StoreError::other(anyhow::anyhow!("wrapped key has the wrong size")))
    }

    async fn encrypt_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Vec<u8>>> {
        items
            .iter()
            .map(|(aad, pt)| {
                self.siv()
                    .encrypt([aad.as_slice()], pt.as_slice())
                    .map_err(|_| StoreError::other(anyhow::anyhow!("encrypting a name failed")))
            })
            .collect()
    }

    async fn decrypt_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Option<Vec<u8>>>> {
        Ok(items.iter().map(|(aad, ct)| self.siv().decrypt([aad.as_slice()], ct.as_slice()).ok()).collect())
    }
}

#[cfg(feature = "keysvc")]
pub use remote::RemoteKeys;

#[cfg(feature = "keysvc")]
mod remote {
    use super::{DEK_LEN, KeyProvider, WRAPPED_LEN};
    use crate::{Result, StoreError};
    use base64_helpers::{b64, unb64};
    use serde_json::{Value, json};

    mod base64_helpers {
        use data_encoding::BASE64;
        pub fn b64(b: &[u8]) -> String {
            BASE64.encode(b)
        }
        pub fn unb64(s: &str) -> Option<Vec<u8>> {
            BASE64.decode(s.as_bytes()).ok()
        }
    }

    /// Talks to a key service over HTTP (see the module docs for the protocol). Fetches a session token on first
    /// use and again if the service says it expired.
    pub struct RemoteKeys {
        base: String,
        store: String,
        http: reqwest::Client,
        token: tokio::sync::Mutex<Option<String>>,
    }

    fn fail(what: impl std::fmt::Display) -> StoreError {
        StoreError::other(anyhow::anyhow!("key service: {what}"))
    }

    impl RemoteKeys {
        /// `base` is e.g. `http://169.254.169.254`; `store` is the store id the service knows.
        pub fn new(base: &str, store: &str) -> anyhow::Result<Self> {
            Ok(RemoteKeys {
                base: base.trim_end_matches('/').to_owned(),
                store: store.to_owned(),
                http: reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(15))
                    .no_proxy()
                    .build()?,
                token: tokio::sync::Mutex::new(None),
            })
        }

        async fn fresh_token(&self) -> Result<String> {
            let r = self.http.put(format!("{}/v1/token", self.base)).send().await.map_err(fail)?;
            if !r.status().is_success() {
                return Err(fail(format!("token request refused ({})", r.status())));
            }
            let v: Value = r.json().await.map_err(fail)?;
            v["token"].as_str().map(str::to_owned).ok_or_else(|| fail("no token in the response"))
        }

        async fn call(&self, path: &str, body: &Value) -> Result<Value> {
            for attempt in 0..2 {
                let token = {
                    let mut t = self.token.lock().await;
                    if t.is_none() {
                        *t = Some(self.fresh_token().await?);
                    }
                    t.clone().unwrap_or_default()
                };
                let r = self
                    .http
                    .post(format!("{}/v1/stores/{}/{path}", self.base, self.store))
                    .bearer_auth(token)
                    .json(body)
                    .send()
                    .await
                    .map_err(fail)?;
                let status = r.status();
                if status.as_u16() == 401 && attempt == 0 {
                    *self.token.lock().await = None;
                    continue;
                }
                let v: Value = r.json().await.map_err(fail)?;
                if !status.is_success() {
                    return Err(fail(format!("{} ({status})", v["error"].as_str().unwrap_or("refused"))));
                }
                return Ok(v);
            }
            Err(fail("token kept being refused"))
        }
    }

    #[async_trait::async_trait]
    impl KeyProvider for RemoteKeys {
        async fn wrap(&self, aad: &[u8], dek: &[u8; DEK_LEN]) -> Result<[u8; WRAPPED_LEN]> {
            let v = self.call("wrap", &json!({ "aad": b64(aad), "dek": b64(dek) })).await?;
            v["wrapped"]
                .as_str()
                .and_then(unb64)
                .and_then(|w| w.try_into().ok())
                .ok_or_else(|| fail("malformed wrapped key"))
        }

        async fn unwrap(&self, aad: &[u8], wrapped: &[u8; WRAPPED_LEN]) -> Result<[u8; DEK_LEN]> {
            let v = self.call("unwrap", &json!({ "aad": b64(aad), "wrapped": b64(wrapped) })).await?;
            v["dek"]
                .as_str()
                .and_then(unb64)
                .and_then(|d| d.try_into().ok())
                .ok_or_else(|| fail("malformed data key"))
        }

        async fn encrypt_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Vec<u8>>> {
            let mut out = Vec::with_capacity(items.len());
            for chunk in items.chunks(256) {
                let body = json!({ "items": chunk.iter().map(|(a, p)| json!({ "aad": b64(a), "pt": b64(p) })).collect::<Vec<_>>() });
                let v = self.call("names/encrypt", &body).await?;
                let arr = v["items"].as_array().filter(|a| a.len() == chunk.len()).ok_or_else(|| fail("malformed names"))?;
                for x in arr {
                    out.push(x.as_str().and_then(unb64).ok_or_else(|| fail("malformed name"))?);
                }
            }
            Ok(out)
        }

        async fn decrypt_names(&self, items: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Option<Vec<u8>>>> {
            let mut out = Vec::with_capacity(items.len());
            for chunk in items.chunks(256) {
                let body = json!({ "items": chunk.iter().map(|(a, c)| json!({ "aad": b64(a), "ct": b64(c) })).collect::<Vec<_>>() });
                let v = self.call("names/decrypt", &body).await?;
                let arr = v["items"].as_array().filter(|a| a.len() == chunk.len()).ok_or_else(|| fail("malformed names"))?;
                for x in arr {
                    out.push(match x {
                        Value::Null => None,
                        other => Some(other.as_str().and_then(unb64).ok_or_else(|| fail("malformed name"))?),
                    });
                }
            }
            Ok(out)
        }
    }
}
