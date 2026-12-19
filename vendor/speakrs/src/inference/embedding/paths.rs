use std::fs;
use std::path::{Path, PathBuf};

#[cfg(feature = "coreml")]
use crate::inference::coreml::coreml_model_path;

pub(super) fn split_fbank_model_path(model_path: &Path) -> PathBuf {
    model_path.with_file_name("wespeaker-fbank.onnx")
}

pub(super) fn split_fbank_batched_model_path(model_path: &Path) -> PathBuf {
    model_path.with_file_name("wespeaker-fbank-b32.onnx")
}

pub(super) fn split_tail_model_path(model_path: &Path, batch_size: usize) -> PathBuf {
    if batch_size == 1 {
        model_path.with_file_name("wespeaker-voxceleb-resnet34-tail.onnx")
    } else {
        model_path.with_file_name(format!(
            "wespeaker-voxceleb-resnet34-tail-b{batch_size}.onnx"
        ))
    }
}

pub(super) fn multi_mask_model_paths(model_path: &Path) -> [PathBuf; 2] {
    let batch = super::MULTI_MASK_BATCH_SIZE;
    [
        model_path.with_file_name("wespeaker-multimask-tail.onnx"),
        model_path.with_file_name(format!("wespeaker-multimask-tail-b{batch}.onnx")),
    ]
}

#[test]
fn multi_mask_uses_the_downloaded_batch_variant() {
    let [single, batch] = multi_mask_model_paths(Path::new("models/base.onnx"));
    assert_eq!(single, Path::new("models/wespeaker-multimask-tail.onnx"));
    assert_eq!(batch, Path::new("models/wespeaker-multimask-tail-b32.onnx"));
}

#[cfg(feature = "coreml")]
pub(super) fn fp32_coreml_path(model_path: &Path) -> PathBuf {
    coreml_model_path(model_path)
}

pub(super) fn read_min_num_samples(path: &Path) -> Option<usize> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}
