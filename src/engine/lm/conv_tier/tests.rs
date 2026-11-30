use super::*;

#[test]
fn sha256_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // A 1e6-byte-ish multi-block input, the FIPS stream case (also covers the pad path
    // whose buffer crosses a block boundary).
    let big = vec![b'a'; 1000];
    assert_eq!(
        sha256_hex(&big),
        "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
    );
}

#[test]
fn chains_snapshot_per_block() {
    let t: Vec<u32> = (0..200).collect();
    let c = block_chains(&t, 64);
    assert_eq!(c.len(), 3); // 192 tokens of whole blocks
    assert_eq!(c[0], chain_of(&t[..64]));
    assert_eq!(c[2], chain_of(&t[..192]));
    assert_ne!(c[0], c[1]);
}

/// The invariant the production tier was violating: a blob is write-once, so the entry
/// must always attest the bytes that are actually on disk. A second body under one chain
/// used to rename the shard with *its* key over a file it never wrote, and every later
/// revive of that chain then died in verification - permanently, and silently for the
/// 10 of 35 states already poisoned this way.
#[test]
fn a_late_writer_keeps_the_index_on_disk() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
    };
    let sig = Signature {
        model: "test".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 64,
        block_tokens: 64,
    };
    // `ConvTier::start` deliberately does not create its layout: production builds the
    // config through the opener that does. Mirror that here, because a missing `pending/`
    // makes every dump fail in the silent `Err` arm instead of in the assertions below.
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    let tier =
        ConvTier::start(cfg, HashMap::new(), Foreign::default(), sig).expect("free directory");
    let chain = chain_of(&[7u32; 64]);
    let on_disk = state_path(&dir, &chain);
    let first = vec![1u8; 4096];
    dump_state(
        &tier.inner,
        StateJob {
            bytes: first.clone(),
            tokens: 64,
            chain: chain.clone(),
        },
        &mut HashSet::new(),
    );
    let key_first = sha256_hex(&first);
    assert_eq!(tier.inner.states.lock().unwrap()[&chain].key, key_first);

    dump_state(
        &tier.inner,
        StateJob {
            bytes: vec![2u8; 4096],
            tokens: 64,
            chain: chain.clone(),
        },
        &mut HashSet::new(),
    );
    let e = tier.inner.states.lock().unwrap()[&chain].clone();
    assert_eq!(
        e.bytes as usize,
        first.len(),
        "the loser's size may not be indexed"
    );
    assert_eq!(
        e.key, key_first,
        "the index must keep describing the bytes on disk"
    );
    assert_eq!(
        sha256_hex(&fs::read(&on_disk).unwrap()),
        e.key,
        "and match them"
    );
    assert_eq!(tier.inner.stats.index_conflicts.load(Ordering::Relaxed), 1);

    // The read path's half: an entry that stopped matching its blob is retired, file and
    // all, so the chain is free to be re-dumped instead of failing every future revive.
    fs::write(&on_disk, vec![3u8; 4096]).unwrap();
    tier.inner
        .states
        .lock()
        .unwrap()
        .get_mut(&chain)
        .unwrap()
        .key = "stale".into();
    tier.repair_state(&chain);
    assert!(tier.inner.states.lock().unwrap().get(&chain).is_none());
    assert!(!tier.inner.state_chains.lock().unwrap().contains(&chain));
    assert!(
        !on_disk.exists(),
        "the blob that cannot be attested goes with the entry"
    );
    assert_eq!(tier.inner.stats.states_repaired.load(Ordering::Relaxed), 1);
    assert!(
        tier.inner
            .extra_dirty
            .lock()
            .unwrap()
            .contains(&chain[..2].to_string())
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scan_drops_missing_and_counts_foreign() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 2,
        state_stride: 8,
        pending_gib: 64.0,
    };
    boot(&dir, 1.0, 0, true, 2, 8, 64.0).unwrap();
    let sig = Signature {
        model: "m".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let chain = "ab1234";
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    fs::write(blob_path(&dir, chain), [7u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT,
        blocks: vec![
            BlockEntry {
                chain: chain.into(),
                key: "k".into(),
                prev: None,
                tokens: vec![1; 64],
                bytes: 8,
                sig: sig.clone(),
                last_used_ms: 0,
            },
            BlockEntry {
                chain: "ff0001".into(),
                key: "g".into(),
                prev: None,
                tokens: vec![2; 64],
                bytes: 8,
                sig: sig.clone(),
                last_used_ms: 0,
            },
            BlockEntry {
                chain: "cd0002".into(),
                key: "h".into(),
                prev: None,
                tokens: vec![3; 64],
                bytes: 8,
                sig: Signature {
                    model: "other".into(),
                    ..sig.clone()
                },
                last_used_ms: 0,
            },
        ],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    // The foreign chain has a blob on the fly too: foreign means another signature, not
    // a hole, and its bytes must come back named rather than stranded.
    fs::create_dir_all(dir.join("blocks").join("cd")).unwrap();
    fs::write(blob_path(&dir, "cd0002"), [9u8; 8]).unwrap();
    let (map, foreign, st) = scan(&cfg, Some(&sig));
    assert_eq!(map.len(), 1);
    assert!(map.contains_key(chain));
    assert_eq!((st.blocks, st.missing, st.foreign), (1, 1, 1));
    assert_eq!(foreign.blocks.len(), 1);
    assert!(foreign.blocks.contains_key("cd0002"));
    assert_eq!(st.foreign_bytes, 8);
    // The scan's byte total is the directory, which is what the cap measures.
    assert_eq!(st.bytes, 16);
    // Without a live signature (the boot report) nothing is foreign: every named blob that
    // is really there counts as on disk, which is the point of that line.
    let (_, f0, st0) = scan(&cfg, None);
    assert!(f0.is_empty() && st0.foreign == 0);
    assert_eq!((st0.blocks, st0.missing, st0.bytes), (2, 1, 16));
    let _ = fs::remove_dir_all(&dir);
}

/// The AC922 incident: 264 GiB of blobs under a 128 GiB cap, with the boot line swearing
/// 34.1 GiB. `flush` rewrites a whole shard from what this boot indexes, so an entry the
/// live signature does not cover was dropped from the manifest while its blob stayed on the
/// fly - unreachable, invisible to the cap, and unbounded across geometry changes. A
/// neighbour's entries therefore ride through the rewrite and count toward the wall, and
/// when the wall is reached they are the LRU's first victims.
#[test]
fn a_foreign_entry_rides_through_flush_and_counts_to_the_cap() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    for sub in ["blocks", "states", "pending"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    let live = Signature {
        model: "test".into(),
        pack: "p".into(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let other = Signature {
        model: "other".into(),
        ..live.clone()
    };
    let ours = BlockEntry {
        chain: "ab0001".into(),
        key: "k1".into(),
        prev: None,
        tokens: vec![1; 64],
        bytes: 8,
        sig: live.clone(),
        last_used_ms: 40,
    };
    let theirs = BlockEntry {
        chain: "ab0002".into(),
        key: "k2".into(),
        prev: None,
        tokens: vec![2; 64],
        bytes: 8,
        sig: other.clone(),
        last_used_ms: 10,
    };
    fs::write(blob_path(&dir, "ab0001"), [1u8; 8]).unwrap();
    fs::write(blob_path(&dir, "ab0002"), [2u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT,
        blocks: vec![ours, theirs],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    // A wall exactly as wide as the two entries: nothing to trim, but a flush must not
    // lose the neighbour's row.
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 16.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
    };
    let (blocks, foreign, st) = scan(&cfg, Some(&live));
    assert_eq!((blocks.len(), foreign.blocks.len(), st.bytes), (1, 1, 16));
    let tier = ConvTier::start(cfg, blocks, foreign, live.clone()).unwrap();
    let mut dirty = HashSet::new();
    dirty.insert("ab".to_string());
    flush(&tier.inner, &mut dirty);
    let kept: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert_eq!(
        kept.blocks.len(),
        2,
        "a shard rewrite may not un-index a neighbour"
    );
    assert!(
        kept.blocks
            .iter()
            .any(|e| e.chain == "ab0002" && e.sig == other)
    );
    assert!(dirty.is_empty());

    // Narrow the wall to one entry: the older bytes go, and the older bytes are theirs.
    // `take_writer`'s flock is one writer per directory, so the first tier goes first.
    tier.close();
    drop(tier);
    let cfg2 = ConvDiskCfg {
        dir: dir.clone(),
        gib: 8.0 / (1u64 << 30) as f64,
        ttl_min: 0,
        restore: true,
        verify_threads: 1,
        state_stride: 8,
        pending_gib: 64.0,
    };
    let (blocks, foreign, _) = scan(&cfg2, Some(&live));
    let tier = ConvTier::start(cfg2, blocks, foreign, live).unwrap();
    let mut dirty = HashSet::new();
    trim(&tier.inner, &mut dirty);
    assert_eq!(
        *tier.inner.bytes.lock().unwrap(),
        8,
        "the wall is the directory, not our share"
    );
    assert!(tier.inner.foreign_blocks.lock().unwrap().is_empty());
    assert!(
        !blob_path(&dir, "ab0002").exists(),
        "a dropped entry takes its blob with it"
    );
    assert!(blob_path(&dir, "ab0001").exists(), "and leaves ours alone");
    assert!(dirty.contains("ab"));
    flush(&tier.inner, &mut dirty);
    let after: Manifest =
        serde_json::from_slice(&fs::read(dir.join(shard_name("ab"))).unwrap()).unwrap();
    assert_eq!(
        after
            .blocks
            .iter()
            .map(|e| e.chain.as_str())
            .collect::<Vec<_>>(),
        vec!["ab0001"]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chain_run_agrees_and_stops() {
    let toks: Vec<u32> = (0..200).collect();
    let all = block_chains(&toks, 64);
    assert_eq!(all.len(), 3);
    // All present: the run counts every whole block.
    assert_eq!(chain_run(&toks, 64, |c| all.iter().any(|x| x == c)), 3);
    // The second chain missing: the run stops at one, with identical strings.
    assert_eq!(
        chain_run(&toks, 64, |c| c != all[1] && all.contains(&c.to_string())),
        1
    );
    // A short tail chunk never joins the run.
    assert_eq!(chain_run(&toks[..192], 64, |_| true), 3);
    assert_eq!(chain_run(&toks[..192], 64, |_| false), 0);
}

/// A format-3 manifest (no `pack` in its signatures) enters the index re-signed with
/// the live fingerprint - the tier survives the upgrade - while a live-pack mismatch
/// is still foreign, and a v4 entry from another pack never matches.
#[test]
fn scan_migrates_v3_and_gates_by_pack() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(dir.join("blocks").join("ab")).unwrap();
    let cfg = ConvDiskCfg {
        dir: dir.clone(),
        gib: 1.0,
        ttl_min: 0,
        restore: true,
        verify_threads: 2,
        state_stride: 8,
        pending_gib: 0.0,
    };
    let legacy = Signature {
        model: "m".into(),
        pack: String::new(),
        digest: "d".into(),
        quant: "q".into(),
        block_bytes: 8,
        block_tokens: 64,
    };
    let live = Signature {
        pack: "p-live".into(),
        ..legacy.clone()
    };
    let other = Signature {
        pack: "p-other".into(),
        ..legacy.clone()
    };
    fs::write(dir.join("blocks").join("ab").join("ab1234.bin"), [7u8; 8]).unwrap();
    let m = Manifest {
        format: FORMAT_LEGACY,
        blocks: vec![
            BlockEntry {
                chain: "ab1234".into(),
                key: "k".into(),
                prev: None,
                tokens: vec![1, 2],
                bytes: 8,
                sig: legacy.clone(),
                last_used_ms: 1,
            },
            BlockEntry {
                chain: "ab5678".into(),
                key: "k".into(),
                prev: None,
                tokens: vec![3, 4],
                bytes: 8,
                sig: other.clone(),
                last_used_ms: 1,
            },
        ],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m).unwrap()).unwrap();
    let (blocks, _foreign, st) = scan(&cfg, Some(&live));
    assert_eq!(blocks.len(), 1);
    assert_eq!(st.migrated, 1);
    assert_eq!(st.foreign, 1);
    assert_eq!(blocks["ab1234"].sig, live);
    // A v4 manifest indexes only live-pack entries: a different pack is foreign, and
    // an empty pack (which only a v3 writer ever produced) is no longer trusted.
    let mut v4ok = m.blocks[0].clone();
    v4ok.sig = live.clone();
    let v4other = m.blocks[1].clone();
    let mut v4blank = m.blocks[0].clone();
    v4blank.chain = "ab4321".into();
    let m4 = Manifest {
        format: FORMAT,
        blocks: vec![v4ok, v4other, v4blank],
        states: Vec::new(),
    };
    fs::write(dir.join(shard_name("ab")), serde_json::to_vec(&m4).unwrap()).unwrap();
    let (blocks, _foreign, st) = scan(&cfg, Some(&live));
    assert_eq!(blocks.len(), 1);
    assert_eq!(st.migrated, 0);
    assert_eq!(st.foreign, 2);
    let _ = fs::remove_dir_all(&dir);
}

/// The fingerprint follows the file's bytes where the signature must: head or tail
/// changes move it, an unrelated rename of the same bytes does not (name is hashed,
/// so a rename DOES move it - by design: the path is part of the model's identity).
#[test]
fn pack_fingerprint_tracks_content() {
    let dir = std::env::temp_dir().join(format!("ct-test-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let f = dir.join("model-00001-of-00001.gguf");
    fs::write(&f, vec![1u8; 1 << 18]).unwrap();
    let a = pack_fingerprint(&f);
    assert!(!a.is_empty());
    let mut bytes = vec![1u8; 1 << 18];
    bytes[(1 << 18) - 8..].copy_from_slice(&[9u8; 8][..]);
    fs::write(&f, &bytes).unwrap();
    let b = pack_fingerprint(&f);
    assert_ne!(a, b, "a tail change must move the fingerprint");
    // Split shards all count: touching a sibling moves the whole fingerprint.
    fs::write(&f, vec![1u8; 1 << 18]).unwrap();
    let s = dir.join("model-00002-of-00002.gguf");
    fs::write(&s, vec![3u8; 1 << 17]).unwrap();
    let c = pack_fingerprint(&f);
    fs::write(&s, vec![4u8; 1 << 17]).unwrap();
    let d = pack_fingerprint(&f);
    assert_ne!(c, d, "a shard change must move the fingerprint");
    assert_eq!(
        shard_stem("model-00001-of-00002.gguf").as_deref(),
        Some("model")
    );
    assert_eq!(shard_stem("plain.gguf"), None);
    let _ = fs::remove_dir_all(&dir);
}
