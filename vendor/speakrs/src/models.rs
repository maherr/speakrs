use std::path::{Path, PathBuf};

#[cfg(feature = "online")]
use crate::inference::ExecutionMode;

const SEGMENTATION_ONNX: &str = "segmentation-3.0.onnx";
const EMBEDDING_ONNX: &str = "wespeaker-voxceleb-resnet34.onnx";

pub(crate) fn batched_model_path(model_path: &Path, batch_size: usize) -> Option<PathBuf> {
    let file_name = model_path.file_name()?.to_str()?;
    let stem = file_name.strip_suffix(".onnx")?;
    Some(model_path.with_file_name(format!("{stem}-b{batch_size}.onnx")))
}

/// Resolved model paths for the speakrs pipeline
///
/// Captures the three root paths needed by [`SegmentationModel`], [`EmbeddingModel`],
/// and `PldaTransform`. Variant models (batched, CoreML, split) are derived
/// internally by each model constructor from the base ONNX path.
///
/// [`SegmentationModel`]: crate::inference::segmentation::SegmentationModel
/// [`EmbeddingModel`]: crate::inference::embedding::EmbeddingModel
#[derive(Debug, Clone)]
pub struct ModelBundle {
    segmentation_onnx: PathBuf,
    embedding_onnx: PathBuf,
    plda_dir: PathBuf,
}

impl ModelBundle {
    /// Resolve paths from a local directory containing all model files
    pub fn from_dir(models_dir: impl Into<PathBuf>) -> Self {
        let dir = models_dir.into();
        Self {
            segmentation_onnx: dir.join(SEGMENTATION_ONNX),
            embedding_onnx: dir.join(EMBEDDING_ONNX),
            plda_dir: dir,
        }
    }

    /// Download models from HuggingFace and resolve paths
    #[cfg(feature = "online")]
    pub fn from_pretrained(mode: ExecutionMode) -> Result<Self, hf_hub::api::sync::ApiError> {
        let manager = ModelManager::new()?;
        let dir = manager.ensure(mode)?;
        Ok(Self::from_dir(dir))
    }

    /// Base ONNX path for the segmentation model
    pub fn segmentation_path(&self) -> &Path {
        &self.segmentation_onnx
    }

    /// Base ONNX path for the embedding model
    pub fn embedding_path(&self) -> &Path {
        &self.embedding_onnx
    }

    /// Directory containing PLDA parameter files
    pub fn plda_dir(&self) -> &Path {
        &self.plda_dir
    }
}

#[cfg(feature = "online")]
const HF_REPO: &str = "avencera/speakrs-models";

/// Manages downloading and caching speakrs ONNX models from HuggingFace
#[cfg(feature = "online")]
pub struct ModelManager {
    repo: hf_hub::api::sync::ApiRepo,
}

#[cfg(feature = "online")]
impl ModelManager {
    /// Create a manager using the default HuggingFace cache directory
    pub fn new() -> Result<Self, hf_hub::api::sync::ApiError> {
        let api = hf_hub::api::sync::Api::new()?;
        let repo = api.model(HF_REPO.to_string());
        Ok(Self { repo })
    }

    /// Create a manager with a custom cache directory
    pub fn with_cache_dir(cache_dir: PathBuf) -> Result<Self, hf_hub::api::sync::ApiError> {
        let api =
            hf_hub::api::sync::ApiBuilder::from_cache(hf_hub::Cache::new(cache_dir)).build()?;
        let repo = api.model(HF_REPO.to_string());
        Ok(Self { repo })
    }

    /// Download a single file, returns path to cached copy
    pub fn get(&self, filename: impl AsRef<str>) -> Result<PathBuf, hf_hub::api::sync::ApiError> {
        self.repo.get(filename.as_ref())
    }

    /// Ensure all files for a mode are downloaded, return base models dir
    pub fn ensure(&self, mode: ExecutionMode) -> Result<PathBuf, hf_hub::api::sync::ApiError> {
        let files = required_files(mode);
        // The first base file and all mode-specific files share a snapshot directory.
        let first = self.get(&files[0])?;
        for file in &files[1..] {
            self.get(file)?;
        }
        let Some(parent) = first.parent() else {
            return Ok(first);
        };
        Ok(parent.to_path_buf())
    }
}

#[cfg(feature = "online")]
const PLDA_FILES: &[&str] = &[
    "plda_lda.npy",
    "plda_tr.npy",
    "plda_mu.npy",
    "plda_psi.npy",
    "plda_mean1.npy",
    "plda_mean2.npy",
    "wespeaker-voxceleb-resnet34.min_num_samples.txt",
];

#[cfg(feature = "online")]
const ONNX_FILES: &[&str] = &[
    SEGMENTATION_ONNX,
    EMBEDDING_ONNX,
    "wespeaker-voxceleb-resnet34.onnx.data",
];

#[cfg(feature = "online")]
fn mlmodelc_files(name: &str) -> Vec<String> {
    vec![
        format!("{name}/model.mil"),
        format!("{name}/coremldata.bin"),
        format!("{name}/weights/weight.bin"),
        format!("{name}/analytics/coremldata.bin"),
    ]
}

#[cfg(feature = "online")]
fn required_files(mode: ExecutionMode) -> Vec<String> {
    let mut files: Vec<_> = PLDA_FILES
        .iter()
        .chain(ONNX_FILES)
        .map(|s| s.to_string())
        .collect();
    if matches!(mode, ExecutionMode::Cpu | ExecutionMode::MiGraphX) {
        return files;
    }

    // The split backend always opens the single-speaker tail, even with multi-mask models.
    files.extend(
        [
            "wespeaker-fbank.onnx",
            "wespeaker-fbank-b32.onnx",
            "wespeaker-voxceleb-resnet34-tail.onnx",
            "segmentation-3.0-b32.onnx",
        ]
        .map(String::from),
    );
    if matches!(mode, ExecutionMode::Cuda | ExecutionMode::CudaFast) {
        files.extend(
            [
                "wespeaker-multimask-tail.onnx",
                "wespeaker-multimask-tail-b32.onnx",
                "wespeaker-voxceleb-resnet34-b64.onnx",
            ]
            .map(String::from),
        );
    } else {
        files.push("wespeaker-voxceleb-resnet34-tail-b3.onnx".to_string());
        files.push("wespeaker-voxceleb-resnet34-tail-b32.onnx".to_string());
        for model in [
            "segmentation-3.0-b32.mlmodelc",
            "segmentation-3.0.mlmodelc",
            "wespeaker-fbank-b32.mlmodelc",
            "wespeaker-fbank.mlmodelc",
            "wespeaker-voxceleb-resnet34-tail-b3.mlmodelc",
            "wespeaker-voxceleb-resnet34-tail-b32.mlmodelc",
            "wespeaker-voxceleb-resnet34-tail.mlmodelc",
        ] {
            files.extend(mlmodelc_files(model));
        }
    }

    files
}

#[cfg(all(test, feature = "online"))]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn each_mode_has_one_complete_model_set() {
        use ExecutionMode::*;
        for mode in [Cpu, MiGraphX, Cuda, CudaFast, CoreMl, CoreMlFast] {
            let files = required_files(mode);
            let unique: HashSet<_> = files.iter().map(String::as_str).collect();
            assert_eq!(unique.len(), files.len(), "{mode}");
            for file in PLDA_FILES.iter().chain(ONNX_FILES) {
                assert!(unique.contains(file), "{mode} needs {file}");
            }
            let split = !matches!(mode, Cpu | MiGraphX);
            assert_eq!(unique.contains("wespeaker-fbank.onnx"), split);
            assert_eq!(
                unique.contains("wespeaker-voxceleb-resnet34-tail.onnx"),
                split,
                "{mode}"
            );
            assert_eq!(
                unique.contains("wespeaker-multimask-tail-b32.onnx"),
                matches!(mode, Cuda | CudaFast)
            );
            let expected = match mode {
                Cpu | MiGraphX => 10,
                Cuda | CudaFast => 17,
                CoreMl | CoreMlFast => 44,
            };
            assert_eq!(files.len(), expected, "{mode}");
        }
    }
}

#[test]
fn batch_names_preserve_directory_and_model_version() {
    assert_eq!(
        batched_model_path(Path::new("audio/segmentation-3.0.onnx"), 32),
        Some(PathBuf::from("audio/segmentation-3.0-b32.onnx"))
    );
    assert_eq!(batched_model_path(Path::new("model.bin"), 64), None);
}
