#[cfg(feature = "coreml")]
use ndarray::{Array2, Array3};

use super::SegmentationError;

/// Streaming includes a padded final window only for recordings longer than one window.
pub(crate) fn streaming_total_windows(len: usize, width: usize, step: usize) -> usize {
    if len < width {
        return 0;
    }
    let full = (len - width) / step + 1;
    full + usize::from(len > width && full * step < len)
}

pub(super) struct SegmentationWindows<'a> {
    audio: &'a [f32],
    window_samples: usize,
    step_samples: usize,
    total: usize,
    padded: Option<Vec<f32>>,
}

impl<'a> SegmentationWindows<'a> {
    pub(super) fn collect(audio: &'a [f32], window_samples: usize, step_samples: usize) -> Self {
        let total = streaming_total_windows(audio.len(), window_samples, step_samples);
        let padded = total
            .checked_sub(1)
            .map(|last| &audio[last * step_samples..])
            .filter(|tail| tail.len() < window_samples)
            .map(|tail| {
                let mut padded = tail.to_vec();
                padded.resize(window_samples, 0.0);
                padded
            });
        Self {
            audio,
            window_samples,
            step_samples,
            total,
            padded,
        }
    }

    pub(super) fn total_windows(&self) -> usize {
        self.total
    }

    pub(super) fn is_empty(&self) -> bool {
        self.total == 0
    }

    pub(super) fn window(
        &self,
        idx: usize,
        context: &'static str,
    ) -> Result<&[f32], SegmentationError> {
        if idx >= self.total {
            return Err(SegmentationError::Invariant {
                context,
                message: format!(
                    "window index {idx} exceeded total window count {}",
                    self.total
                ),
            });
        }
        if idx + 1 == self.total
            && let Some(tail) = &self.padded
        {
            return Ok(tail);
        }
        let start = idx * self.step_samples;
        Ok(&self.audio[start..start + self.window_samples])
    }
}

#[cfg(feature = "coreml")]
pub(super) fn array3_slice<'a>(
    buffer: &'a Array3<f32>,
    context: &'static str,
) -> Result<&'a [f32], SegmentationError> {
    buffer
        .as_slice()
        .ok_or_else(|| SegmentationError::Invariant {
            context,
            message: "input buffer was not contiguous".to_owned(),
        })
}

#[cfg(feature = "coreml")]
pub(super) fn segmentation_array(
    frames: usize,
    classes: usize,
    data: Vec<f32>,
    context: &'static str,
) -> Result<Array2<f32>, SegmentationError> {
    Array2::from_shape_vec((frames, classes), data).map_err(|error| SegmentationError::Invariant {
        context,
        message: format!("invalid segmentation output shape: {error}"),
    })
}

#[cfg(feature = "coreml")]
pub(super) fn segmentation_array_from_slice(
    frames: usize,
    classes: usize,
    data: &[f32],
    context: &'static str,
) -> Result<Array2<f32>, SegmentationError> {
    segmentation_array(frames, classes, data.to_vec(), context)
}

#[cfg(feature = "coreml")]
pub(super) fn worker_panic(worker: &'static str) -> SegmentationError {
    SegmentationError::WorkerPanic {
        worker: worker.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_windows_match_audio_and_pad_only_a_real_tail() {
        let samples: Vec<_> = (1..=36).map(|v| v as f32).collect();
        for len in 0..=samples.len() {
            let audio = &samples[..len];
            for width in 1..=10 {
                for step in 1..=12 {
                    let windows = SegmentationWindows::collect(audio, width, step);
                    let mut expected: Vec<_> = audio
                        .windows(width)
                        .step_by(step)
                        .map(<[_]>::to_vec)
                        .collect();
                    let next = expected.len() * step;
                    if len > width && next < len {
                        let mut tail = audio[next..].to_vec();
                        tail.resize(width, 0.);
                        expected.push(tail);
                    }
                    assert_eq!(windows.total_windows(), expected.len());
                    for (i, window) in expected.iter().enumerate() {
                        assert_eq!(windows.window(i, "test").unwrap(), window);
                    }
                    assert!(windows.window(expected.len(), "test").is_err());
                }
            }
        }
    }
}
