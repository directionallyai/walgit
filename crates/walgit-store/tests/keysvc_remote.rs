//! A sealed store whose keys come from an HTTP key service (the protocol of unkernel-rs's `keysvc.rs`), against a small
//! in-test server backed by `LocalKeys`, so the same bytes are produced as with local keys.

use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

use axum::{Router, body::Bytes as AxBytes, extract::State, http::{HeaderMap, Method, StatusCode, Uri}, response::IntoResponse};
use bytes::Bytes;
use data_encoding::BASE64;
use serde_json::{Value, json};
use walgit_store::{
    DynStore, ObjectStoreExt, PutMode,
    keys::{KeyProvider, KeySet, LocalKeys, RemoteKeys},
    memory::MemoryStore,
    sealed::SealedStore,
};

const STORE: &str = "acme/app";

struct Svc {
    keys: LocalKeys,
    token: String,
    calls: AtomicUsize,
    tokens_issued: AtomicUsize,
    expire_next: AtomicUsize,
}

fn dec(v: &Value) -> Vec<u8> {
    BASE64.decode(v.as_str().unwrap_or_default().as_bytes()).unwrap_or_default()
}

async fn handler(State(s): State<Arc<Svc>>, m: Method, uri: Uri, h: HeaderMap, body: AxBytes) -> impl IntoResponse {
    let path = uri.path().to_string();
    s.calls.fetch_add(1, Ordering::SeqCst);
    if path == "/v1/token" && m == Method::PUT {
        s.tokens_issued.fetch_add(1, Ordering::SeqCst);
        return (StatusCode::OK, json!({"token": s.token, "expires_in": 3600}).to_string());
    }
    let ok = h.get("authorization").and_then(|v| v.to_str().ok()) == Some(&format!("Bearer {}", s.token))
        && s.expire_next.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1)).is_err();
    if !ok {
        return (StatusCode::UNAUTHORIZED, json!({"error": "missing or expired token"}).to_string());
    }
    let prefix = format!("/v1/stores/{STORE}/");
    let Some(action) = path.strip_prefix(&prefix) else {
        return (StatusCode::NOT_FOUND, json!({"error": "unknown store"}).to_string());
    };
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let out = match action {
        "wrap" => {
            let dek: [u8; 32] = dec(&v["dek"]).try_into().unwrap();
            json!({"wrapped": BASE64.encode(&s.keys.wrap(&dec(&v["aad"]), &dek).await.unwrap())})
        }
        "unwrap" => {
            let w: [u8; 64] = dec(&v["wrapped"]).try_into().unwrap();
            match s.keys.unwrap(&dec(&v["aad"]), &w).await {
                Ok(d) => json!({"dek": BASE64.encode(&d)}),
                Err(e) => return (StatusCode::FORBIDDEN, json!({"error": e.to_string()}).to_string()),
            }
        }
        "names/encrypt" => {
            let items: Vec<_> = v["items"].as_array().unwrap().iter().map(|i| (dec(&i["aad"]), dec(&i["pt"]))).collect();
            json!({"items": s.keys.encrypt_names(&items).await.unwrap().iter().map(|c| BASE64.encode(c)).collect::<Vec<_>>()})
        }
        "names/decrypt" => {
            let items: Vec<_> = v["items"].as_array().unwrap().iter().map(|i| (dec(&i["aad"]), dec(&i["ct"]))).collect();
            json!({"items": s.keys.decrypt_names(&items).await.unwrap().iter().map(|p| p.as_ref().map_or(Value::Null, |p| json!(BASE64.encode(p)))).collect::<Vec<_>>()})
        }
        _ => return (StatusCode::NOT_FOUND, json!({"error": "unknown path"}).to_string()),
    };
    (StatusCode::OK, out.to_string())
}

fn spec() -> KeySet {
    KeySet::parse(&format!("1:{},2:{}", "11".repeat(32), "22".repeat(32))).unwrap()
}

async fn serve() -> (String, Arc<Svc>) {
    let svc = Arc::new(Svc {
        keys: LocalKeys::new(STORE, &spec()),
        token: "t".repeat(64),
        calls: AtomicUsize::new(0),
        tokens_issued: AtomicUsize::new(0),
        expire_next: AtomicUsize::new(0),
    });
    let app = Router::new().fallback(handler).with_state(svc.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, svc)
}

#[tokio::test]
async fn a_sealed_store_over_the_key_service_works_and_matches_local_keys() {
    let (url, svc) = serve().await;
    let backing: DynStore = Arc::new(MemoryStore::new());
    let remote = SealedStore::with_provider(backing.clone(), Arc::new(RemoteKeys::new(&url, STORE).unwrap()));
    let remote: DynStore = Arc::new(remote);
    let payload: Vec<u8> = (0..150_000u32).map(|i| i as u8).collect();
    remote.put_bytes("repos/acme/app/wal/abc.pack", Bytes::from(payload.clone()), PutMode::Overwrite).await.unwrap();
    remote.put_bytes("repos/acme/app/manifest.pb", Bytes::from_static(b"m"), PutMode::Overwrite).await.unwrap();
    let (_, got) = remote.get_bytes("repos/acme/app/wal/abc.pack").await.unwrap().unwrap();
    assert_eq!(got.to_vec(), payload);
    let mut listed = Vec::new();
    let mut l = remote.list("repos/acme/", None);
    while let Some(m) = futures::StreamExt::next(&mut l).await {
        listed.push(m.unwrap().key);
    }
    assert_eq!(listed, ["repos/acme/app/manifest.pb", "repos/acme/app/wal/abc.pack"]);
    assert_eq!(remote.list_prefixes("repos/acme/").await.unwrap(), ["repos/acme/app/"]);
    assert!(svc.calls.load(Ordering::SeqCst) > 0);

    // the bytes are the same format as local keys produce: a store with the same keys, held locally, reads them
    let local: DynStore = Arc::new(SealedStore::with_provider(backing.clone(), Arc::new(LocalKeys::new(STORE, &spec()))));
    let (_, got) = local.get_bytes("repos/acme/app/wal/abc.pack").await.unwrap().unwrap();
    assert_eq!(got.to_vec(), payload);
    // and the other way round
    local.put_bytes("repos/acme/app/log/1.pb", Bytes::from_static(b"entry"), PutMode::Overwrite).await.unwrap();
    let (_, got) = remote.get_bytes("repos/acme/app/log/1.pb").await.unwrap().unwrap();
    assert_eq!(&got[..], b"entry");
}

#[tokio::test]
async fn names_are_asked_for_once_and_remembered() {
    let (url, svc) = serve().await;
    let backing: DynStore = Arc::new(MemoryStore::new());
    let remote: DynStore = Arc::new(SealedStore::with_provider(backing, Arc::new(RemoteKeys::new(&url, STORE).unwrap())));
    remote.put_bytes("a/b/c", Bytes::from_static(b"x"), PutMode::Overwrite).await.unwrap();
    let before = svc.calls.load(Ordering::SeqCst);
    for _ in 0..5 {
        remote.head("a/b/c").await.unwrap();
    }
    assert_eq!(svc.calls.load(Ordering::SeqCst), before, "a known name costs no service call");
}

#[tokio::test]
async fn an_expired_token_is_replaced_once_and_the_call_retried() {
    let (url, svc) = serve().await;
    let backing: DynStore = Arc::new(MemoryStore::new());
    let remote: DynStore = Arc::new(SealedStore::with_provider(backing, Arc::new(RemoteKeys::new(&url, STORE).unwrap())));
    remote.put_bytes("o", Bytes::from_static(b"x"), PutMode::Overwrite).await.unwrap();
    assert_eq!(svc.tokens_issued.load(Ordering::SeqCst), 1);
    svc.expire_next.store(1, Ordering::SeqCst);
    remote.put_bytes("p", Bytes::from_static(b"y"), PutMode::Overwrite).await.unwrap();
    assert_eq!(svc.tokens_issued.load(Ordering::SeqCst), 2, "one new token after the 401");
}

#[tokio::test]
async fn an_unreachable_service_is_an_error_not_a_hang_or_plaintext() {
    let backing: DynStore = Arc::new(MemoryStore::new());
    let remote: DynStore = Arc::new(SealedStore::with_provider(backing.clone(), Arc::new(RemoteKeys::new("http://127.0.0.1:1", STORE).unwrap())));
    let r = remote.put_bytes("o", Bytes::from_static(b"secret"), PutMode::Overwrite).await;
    assert!(r.is_err());
    assert!(backing.list_prefixes("").await.unwrap().is_empty(), "nothing was written");
}
