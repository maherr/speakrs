use std::path::Path;

use super::super::{
    CHUNK_SPEAKER_BATCH_SIZE, EmbeddingModel, ExecutionMode, OrtEmbeddingState, PRIMARY_BATCH_SIZE,
    batched_model_path, configured_primary_batch_size, multi_mask_model_path,
    preallocated_run_options, split_fbank_batched_model_path, split_fbank_model_path,
    split_tail_model_path,
};

impl OrtEmbeddingState {
    // Build a complete replacement before touching the running model.
    pub(in crate::inference::embedding) fn load(
        model_path: &Path,
        mode: ExecutionMode,
    ) -> Result<Self, ort::Error> {
        let batch_size = configured_primary_batch_size(mode);
        let fbank = split_fbank_model_path(model_path);
        let tail = split_tail_model_path(model_path, 1);
        let multi_mask = multi_mask_model_path(model_path, 1);
        let allow_split = mode != ExecutionMode::MiGraphX;
        let use_split = allow_split && fbank.exists() && (tail.exists() || multi_mask.exists());

        let optional_session = |enabled: bool, path: &Path| {
            (enabled && path.exists())
                .then(|| EmbeddingModel::build_session(path, mode))
                .transpose()
        };

        macro_rules! timed {
            ($expr:expr) => {{
                let start = std::time::Instant::now();
                let value = $expr;
                (value, start.elapsed())
            }};
        }

        let (session, session_elapsed) = timed!(EmbeddingModel::build_session(model_path, mode)?);
        let (primary_batched_session, primary_batched_elapsed) = timed!(
            batched_model_path(model_path, batch_size)
                .filter(|path| batch_size > 1 && path.exists())
                .map(|path| EmbeddingModel::build_session(&path, mode))
                .transpose()?
        );
        let (split_fbank_session, split_fbank_elapsed) = timed!(
            use_split
                .then(|| EmbeddingModel::build_fbank_session(&fbank))
                .transpose()?
        );
        let batched_fbank = split_fbank_batched_model_path(model_path);
        let (split_fbank_batched_session, split_fbank_batched_elapsed) = timed!(
            (use_split && batched_fbank.exists())
                .then(|| EmbeddingModel::build_fbank_session(&batched_fbank))
                .transpose()?
        );
        let (split_tail_session, split_tail_elapsed) = timed!(
            use_split
                .then(|| EmbeddingModel::build_session(&tail, mode))
                .transpose()?
        );
        let (split_tail_batched_session, split_tail_batched_elapsed) = timed!(optional_session(
            use_split,
            &split_tail_model_path(model_path, CHUNK_SPEAKER_BATCH_SIZE)
        )?);
        let (split_primary_tail_batched_session, split_primary_tail_batched_elapsed) =
            timed!(optional_session(
                use_split,
                &split_tail_model_path(model_path, PRIMARY_BATCH_SIZE)
            )?);
        let (multi_mask_session, multi_mask_elapsed) =
            timed!(optional_session(allow_split, &multi_mask)?);
        let (multi_mask_batched_session, multi_mask_batched_elapsed) = timed!(optional_session(
            allow_split,
            &multi_mask_model_path(model_path, PRIMARY_BATCH_SIZE)
        )?);

        let total_ms = (session_elapsed
            + primary_batched_elapsed
            + split_fbank_elapsed
            + split_fbank_batched_elapsed
            + split_tail_elapsed
            + split_tail_batched_elapsed
            + split_primary_tail_batched_elapsed
            + multi_mask_elapsed
            + multi_mask_batched_elapsed)
            .as_millis();
        tracing::trace!(
            ort_single_ms = session_elapsed.as_millis(),
            ort_b64_ms = primary_batched_elapsed.as_millis(),
            split_fbank_ms = split_fbank_elapsed.as_millis(),
            split_fbank_b64_ms = split_fbank_batched_elapsed.as_millis(),
            split_tail_ms = split_tail_elapsed.as_millis(),
            split_tail_b32_ms = split_tail_batched_elapsed.as_millis(),
            split_tail_b64_ms = split_primary_tail_batched_elapsed.as_millis(),
            ort_multi_mask_ms = multi_mask_elapsed.as_millis(),
            ort_multi_mask_b64_ms = multi_mask_batched_elapsed.as_millis(),
            total_ms,
            "Embedding model init",
        );

        let primary_batch_run_options = if primary_batched_session.is_some() {
            let mut options =
                preallocated_run_options(batch_size, 256, "primary batched embedding output")?;
            let _ = options.disable_device_sync();
            Some(options)
        } else {
            None
        };

        Ok(Self {
            primary_batch_size: if primary_batched_session.is_some() {
                batch_size
            } else {
                1
            },
            primary_batch_run_options,
            session,
            primary_batched_session,
            split_fbank_session,
            split_fbank_batched_session,
            split_tail_session,
            split_tail_batched_session,
            split_primary_tail_batched_session,
            multi_mask_session,
            multi_mask_batched_session,
        })
    }
}
