use std::path::Path;

use ort::ep;
use ort::session::Session;

use crate::inference::{model_session_builder, with_execution_mode};
use crate::profiling;

use super::{EmbeddingModel, ExecutionMode};

impl EmbeddingModel {
    pub(super) fn build_session(
        model_path: &Path,
        mode: ExecutionMode,
    ) -> Result<Session, ort::Error> {
        let builder = model_session_builder(model_path, 1)?;
        let mut builder = if mode == ExecutionMode::MiGraphX {
            Self::with_migraphx_mode(builder, model_path)?
        } else {
            with_execution_mode(builder, mode)?
        };
        builder.commit_from_file(model_path)
    }

    fn with_migraphx_mode(
        builder: ort::session::builder::SessionBuilder,
        model_path: &Path,
    ) -> Result<ort::session::builder::SessionBuilder, ort::Error> {
        let cache_path = model_path.with_file_name(format!(
            "{}.migraphx.mxr",
            model_path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("model.onnx")
        ));
        let cache_path_str = cache_path.to_string_lossy().into_owned();
        let cache_exists = cache_path
            .metadata()
            .is_ok_and(|meta| meta.is_file() && meta.len() > 0);
        let mut provider = ep::MIGraphX::default()
            .with_device_id(0)
            .with_arena_extend_strategy(ep::ArenaExtendStrategy::SameAsRequested);
        provider = if cache_exists {
            provider.with_load_model(&cache_path_str)
        } else {
            provider.with_save_model(&cache_path_str)
        };

        Ok(builder.with_execution_providers([provider.build().error_on_failure()])?)
    }

    pub(super) fn build_fbank_session(model_path: &Path) -> Result<Session, ort::Error> {
        let threads = std::thread::available_parallelism()
            .map(|count| count.get().min(4))
            .unwrap_or(1);
        let builder = model_session_builder(model_path, threads)?;
        with_execution_mode(builder, ExecutionMode::Cpu)?.commit_from_file(model_path)
    }
}

impl Drop for EmbeddingModel {
    fn drop(&mut self) {
        profiling::finish_ort_profile(&mut self.ort.session, "embedding-single");
        if let Some(session) = self.ort.primary_batched_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-batched");
        }
        if let Some(session) = self.ort.split_fbank_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-split-fbank");
        }
        if let Some(session) = self.ort.split_fbank_batched_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-split-fbank-batched");
        }
        if let Some(session) = self.ort.split_tail_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-split-tail");
        }
        if let Some(session) = self.ort.split_tail_batched_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-split-tail-batched");
        }
        if let Some(session) = self.ort.split_primary_tail_batched_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-split-tail-primary-batched");
        }
        if let Some(session) = self.ort.multi_mask_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-multi-mask");
        }
        if let Some(session) = self.ort.multi_mask_batched_session.as_mut() {
            profiling::finish_ort_profile(session, "embedding-multi-mask-batched");
        }
    }
}
