use std::error::Error;
use std::ffi::OsStr;
use std::path::Path;

use speakrs::{DiarizationResult, ExecutionMode, OwnedDiarizationPipeline};

pub type ExampleResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

pub fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "speakrs=info".parse().unwrap()),
        )
        .with_writer(std::io::stderr)
        .try_init();
}

#[allow(dead_code)]
pub fn file_id_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(OsStr::to_str)
        .unwrap_or("file1")
        .to_owned()
}

pub fn diarize(models_dir: &Path, audio_path: &Path) -> ExampleResult<DiarizationResult> {
    let reader = hound::WavReader::open(audio_path)?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(format!("expected mono WAV, got {} channels", spec.channels).into());
    }
    if spec.sample_rate != 16_000 {
        return Err(format!("expected 16kHz WAV, got {}Hz", spec.sample_rate).into());
    }
    if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        return Err("expected 16-bit PCM WAV".into());
    }

    let audio = reader
        .into_samples::<i16>()
        .map(|sample| sample.map(|s| f32::from(s) / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;
    let mut pipeline = OwnedDiarizationPipeline::from_dir(models_dir, ExecutionMode::Cpu)?;
    Ok(pipeline.run(&audio)?)
}
