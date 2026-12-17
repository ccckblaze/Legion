//! Production gate for the GPU vision tower: every image in `LEGION_TEST_VISION_IMAGES`
//! through the CPU tower (the oracle) and the GPU tower on one card, per-row cosine
//! against llama.cpp-derived reference embeddings (`<image stem>.bin` beside the image:
//! little-endian f32 rows of `n_embd`, with the 20-byte `SVE1` header of
//! Strata's vision-test dumps when present), and GPU against CPU.

use std::path::{Path, PathBuf};

/// A reference dump: `(floats, n_embd when the file carries an SVE1 header)`.
fn read_reference(path: &Path) -> (Vec<f32>, Option<usize>) {
    let bytes = std::fs::read(path).unwrap();
    let (head, n_embd) = if bytes.len() >= 20 && &bytes[0..4] == b"SVE1" {
        let n_embd = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        assert!(n_embd > 0, "{path:?}: a zero SVE1 n_embd");
        (20, Some(n_embd))
    } else {
        (0, None)
    };
    let body = &bytes[head..];
    assert_eq!(body.len() % 4, 0, "{path:?}: not a multiple of 4 bytes");
    let data = body
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    (data, n_embd)
}

fn row_cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn as_rows(data: &[f32], n_embd: usize) -> Vec<&[f32]> {
    data.chunks_exact(n_embd).collect()
}

fn cosines(data: &[f32], reference: &[&[f32]], n_embd: usize) -> (f64, f64) {
    let ours = data.chunks_exact(n_embd);
    assert_eq!(
        ours.len(),
        reference.len(),
        "row count {} vs the reference's {}",
        ours.len(),
        reference.len()
    );
    let mut min = 1.0f64;
    let mut sum = 0.0f64;
    for (a, b) in ours.zip(reference) {
        let c = row_cosine(a, b);
        min = min.min(c);
        sum += c;
    }
    (min, sum / reference.len() as f64)
}

fn load_refs(images: &Path) -> Vec<(PathBuf, Vec<f32>, Option<usize>)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(images)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("png") | Some("jpg") | Some("jpeg") | Some("bmp") | Some("webp")
            )
        })
        .collect();
    files.sort();
    files
        .iter()
        .filter_map(|image| {
            let reference = image.with_extension("bin");
            if !reference.exists() {
                println!(
                    "{}: no reference, skipped",
                    image.file_name().unwrap().to_string_lossy()
                );
                return None;
            }
            let (data, n_embd) = read_reference(&reference);
            Some((image.clone(), data, n_embd))
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU and production reference files"]
fn gpu_tower_cosine_gate() {
    let mmproj = std::env::var("LEGION_TEST_MMPROJ").expect("LEGION_TEST_MMPROJ=<mmproj gguf>");
    let images = std::env::var("LEGION_TEST_VISION_IMAGES")
        .expect("LEGION_TEST_VISION_IMAGES=<dir of images with .bin references>");
    let device: usize = std::env::var("LEGION_TEST_GPU")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();

    let mut cpu =
        legion::vision::Encoder::load(Path::new(&mmproj), legion::ggml::Backend::cpu().unwrap())
            .expect("load the CPU tower");
    let hp = cpu.hparams().clone();
    let mut gpu = legion::vision::GpuEncoder::new(&cpu, device)
        .unwrap()
        .unwrap_or_else(|| panic!("no GPU tower on device {device}"));

    let refs = load_refs(Path::new(&images));
    assert!(!refs.is_empty(), "no <image>.bin references under {images}");

    let mut failures: Vec<String> = Vec::new();
    for (image, reference, ref_embd) in &refs {
        let name = image.file_name().unwrap().to_string_lossy().into_owned();
        let bytes = std::fs::read(image).unwrap();
        let want = cpu.encode_bytes(&bytes).unwrap();
        let n_embd = want.n_embd;
        if let Some(ref_embd) = ref_embd {
            assert_eq!(
                *ref_embd, n_embd,
                "{name}: the reference's n_embd vs the tower's"
            );
        }
        let pre = legion::vision::preprocess(&hp, &bytes).unwrap();
        let got = gpu.encode(&pre).unwrap();
        assert_eq!(got.data.len(), want.data.len(), "{name}: GPU rows vs CPU rows");
        let reference = as_rows(reference, n_embd);
        let (cpu_min, cpu_mean) = cosines(&want.data, &reference, n_embd);
        let (gpu_min, gpu_mean) = cosines(&got.data, &reference, n_embd);
        let (gx_min, gx_mean) = cosines(&got.data, &as_rows(&want.data, n_embd), n_embd);
        println!(
            "{name}: {} x {} px, {} rows of {n_embd}; CPU-vs-ref min {cpu_min:.6} mean \
             {cpu_mean:.6}; GPU-vs-ref min {gpu_min:.6} mean {gpu_mean:.6}; GPU-vs-CPU min \
             {gx_min:.6} mean {gx_mean:.6}",
            pre.width,
            pre.height,
            reference.len()
        );
        if gpu_min <= 0.99 {
            failures.push(format!("{name}: GPU-vs-ref min row cosine {gpu_min:.6}"));
        }
        if gx_min <= 0.99 {
            failures.push(format!("{name}: GPU-vs-CPU min row cosine {gx_min:.6}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
