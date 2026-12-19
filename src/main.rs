use serde::Serialize;
use speakrs::pipeline::{FRAME_DURATION_SECONDS, FRAME_STEP_SECONDS};
use speakrs::{ExecutionMode, ModelManager, OwnedDiarizationPipeline};
use std::env;
#[cfg(unix)]
use std::path::PathBuf;
use std::process;
use std::time::Instant;

#[derive(Serialize)]
struct Segment {
    start: f64,
    end: f64,
    speaker: String,
}

#[derive(Serialize)]
struct DiarizationResult {
    segments: Vec<Segment>,
    speakers: usize,
    duration_secs: f64,
    processing_secs: f64,
    execution_mode: &'static str,
}

#[cfg(unix)]
fn preload_migraphx_tf_stub(
    mode: ExecutionMode,
) -> Result<Option<libloading::os::unix::Library>, String> {
    if !matches!(mode, ExecutionMode::MiGraphX) {
        return Ok(None);
    }

    let path = env::var("MIGRAPHX_TF_STUB_PATH").unwrap_or_else(|_| {
        let data = env::var("XDG_DATA_HOME")
            .or_else(|_| env::var("HOME").map(|h| format!("{h}/.local/share")))
            .unwrap_or_default();
        format!("{data}/gpu-diarization-build/migraphx-install/lib/libmigraphx_tf_stub.so")
    });
    let path = PathBuf::from(path);
    if !path.exists() {
        return Ok(None);
    }

    // RTLD_GLOBAL makes the stub's C++ symbol available to libmigraphx_c.so when ORT loads the EP.
    unsafe {
        libloading::os::unix::Library::open(
            Some(&path),
            libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL,
        )
    }
    .map(Some)
    .map_err(|err| {
        format!(
            "Error preloading MIGraphX TF stub from {}: {err}",
            path.display()
        )
    })
}

#[cfg(not(unix))]
fn preload_migraphx_tf_stub(_mode: ExecutionMode) -> Result<Option<()>, String> {
    Ok(None)
}

fn parse_mode(value: &str) -> Option<ExecutionMode> {
    match value {
        "cpu" => Some(ExecutionMode::Cpu),
        "gpu" | "migraphx" => Some(ExecutionMode::MiGraphX),
        "cuda" => Some(ExecutionMode::Cuda),
        "cuda-fast" => Some(ExecutionMode::CudaFast),
        _ => None,
    }
}

fn parse_args(args: &[String]) -> Result<Option<(ExecutionMode, &str)>, String> {
    let mut mode = ExecutionMode::Cpu;
    let mut wav_path = None;
    let mut args = args.iter().skip(1).map(String::as_str);

    while let Some(arg) = args.next() {
        match arg {
            "--help" | "-h" => return Ok(None),
            "--mode" => {
                let value = args.next().ok_or("Missing value after --mode")?;
                mode = parse_mode(value).ok_or_else(|| {
                    format!(
                        "Unsupported mode `{value}`. Use `cpu`, `migraphx`, `cuda`, or `cuda-fast`."
                    )
                })?;
            }
            flag if flag.starts_with('-') => {
                mode = flag
                    .strip_prefix("--")
                    .and_then(parse_mode)
                    .ok_or_else(|| format!("Unknown flag `{flag}`"))?;
            }
            _ if wav_path.is_some() => return Err("Expected a single WAV file path".into()),
            _ => wav_path = Some(arg),
        }
    }

    Ok(Some((mode, wav_path.ok_or("Missing WAV file path")?)))
}

/// The library's file list for the CUDA modes leaves out one model its loader
/// opens, so a first CUDA run on a clean cache could not start.
const CUDA_EXTRA_MODEL_FILES: &[&str] = &["wespeaker-voxceleb-resnet34-tail.onnx"];

/// The CUDA modes download more model files than the others, and the library
/// picks its code path from the files it finds beside the base models. Their
/// own cache keeps a CPU or MIGraphX run on the files it has always had.
fn cuda_model_cache_dir() -> std::path::PathBuf {
    let base = env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| env::var_os("HOME").map(|home| std::path::PathBuf::from(home).join(".cache")))
        .unwrap_or_else(|| std::path::PathBuf::from(".cache"));
    base.join("speakrs-cli").join("cuda-models")
}

fn load_pipeline(mode: ExecutionMode) -> Result<OwnedDiarizationPipeline, String> {
    if !matches!(mode, ExecutionMode::Cuda | ExecutionMode::CudaFast) {
        return OwnedDiarizationPipeline::from_pretrained(mode).map_err(|e| e.to_string());
    }
    let manager =
        ModelManager::with_cache_dir(cuda_model_cache_dir()).map_err(|e| e.to_string())?;
    let models_dir = manager.ensure(mode).map_err(|e| e.to_string())?;
    for file in CUDA_EXTRA_MODEL_FILES {
        manager.get(file).map_err(|e| e.to_string())?;
    }
    OwnedDiarizationPipeline::from_dir(models_dir, mode).map_err(|e| e.to_string())
}

fn print_usage() {
    eprintln!(
        "Usage: speakrs-cli [--cpu|--gpu|--cuda|--cuda-fast|--mode cpu|migraphx|cuda|cuda-fast] <wav_file>"
    );
    eprintln!("  --gpu is MIGraphX (AMD). --cuda and --cuda-fast are NVIDIA.");
    eprintln!("  Input must be 16kHz mono WAV.");
    eprintln!("  Outputs JSON with speaker segments to stdout.");
}

fn load_wav(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let reader = hound::WavReader::open(path)?;
    let spec = reader.spec();

    if spec.channels != 1 {
        return Err(format!("Expected mono audio, got {} channels", spec.channels).into());
    }
    if spec.sample_rate != 16000 {
        return Err(format!("Expected 16kHz sample rate, got {}", spec.sample_rate).into());
    }

    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .into_samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect(),
        hound::SampleFormat::Float => reader.into_samples::<f32>().map(|s| s.unwrap()).collect(),
    };

    Ok(samples)
}

fn main() {
    let args: Vec<String> = env::args().collect();

    let (mode, wav_path) = match parse_args(&args) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            print_usage();
            process::exit(0);
        }
        Err(message) => {
            eprintln!("{message}");
            print_usage();
            process::exit(1);
        }
    };

    // Load audio
    let samples = match load_wav(wav_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Error loading audio: {}", e);
            process::exit(1);
        }
    };

    let duration_secs = samples.len() as f64 / 16000.0;

    eprintln!("Using {} mode", mode.as_str());

    let _migraphx_tf_stub = match preload_migraphx_tf_stub(mode) {
        Ok(handle) => handle,
        Err(err) => {
            eprintln!("{err}");
            process::exit(1);
        }
    };

    // Initialize pipeline (downloads models on first run)
    let mut pipeline = match load_pipeline(mode) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error initializing pipeline: {}", e);
            process::exit(1);
        }
    };

    // Run diarization
    let start = Instant::now();
    let result = match pipeline.run(&samples) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error running diarization: {}", e);
            process::exit(1);
        }
    };
    let processing_secs = start.elapsed().as_secs_f64();

    // Extract segments
    let raw_segments = result
        .discrete_diarization
        .to_segments(FRAME_STEP_SECONDS, FRAME_DURATION_SECONDS);

    let mut segments: Vec<Segment> = Vec::new();
    let mut speakers = std::collections::HashSet::new();

    for seg in raw_segments {
        speakers.insert(seg.speaker.clone());

        // Merge consecutive segments from same speaker
        if let Some(last) = segments.last_mut() {
            if last.speaker == seg.speaker && (seg.start - last.end).abs() < 0.5 {
                last.end = seg.end;
                continue;
            }
        }

        segments.push(Segment {
            start: seg.start,
            end: seg.end,
            speaker: seg.speaker,
        });
    }

    let output = DiarizationResult {
        segments,
        speakers: speakers.len(),
        duration_secs,
        processing_secs,
        execution_mode: mode.as_str(),
    };

    println!("{}", serde_json::to_string(&output).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(words: &[&str]) -> Vec<String> {
        std::iter::once("speakrs-cli")
            .chain(words.iter().copied())
            .map(String::from)
            .collect()
    }

    #[test]
    fn last_mode_wins_on_either_side_of_the_path() {
        assert_eq!(
            parse_args(&args(&["a.wav"])),
            Ok(Some((ExecutionMode::Cpu, "a.wav")))
        );
        let modes = [
            ("cpu", ExecutionMode::Cpu),
            ("gpu", ExecutionMode::MiGraphX),
            ("migraphx", ExecutionMode::MiGraphX),
            ("cuda", ExecutionMode::Cuda),
            ("cuda-fast", ExecutionMode::CudaFast),
        ];
        for (first, _) in modes {
            for (last, expected) in modes {
                for words in [
                    ["--mode", first, "a.wav", &format!("--{last}")],
                    [&format!("--{first}"), "a.wav", "--mode", last],
                ] {
                    assert_eq!(parse_args(&args(&words)), Ok(Some((expected, "a.wav"))));
                }
            }
        }
    }

    #[test]
    fn usage_and_errors_stop_at_the_first_problem() {
        assert_eq!(parse_args(&args(&["--help"])), Ok(None));
        assert_eq!(parse_args(&args(&["-h", "a", "b"])), Ok(None));
        for (words, message) in [
            (&[][..], "Missing WAV file path"),
            (&["a", "b"], "Expected a single WAV file path"),
            (&["--mode"], "Missing value after --mode"),
            (&["--coreml", "-h"], "Unknown flag `--coreml`"),
            (
                &["--mode", "--cpu"],
                "Unsupported mode `--cpu`. Use `cpu`, `migraphx`, `cuda`, or `cuda-fast`.",
            ),
        ] {
            assert_eq!(parse_args(&args(words)).unwrap_err(), message);
        }
    }
}
