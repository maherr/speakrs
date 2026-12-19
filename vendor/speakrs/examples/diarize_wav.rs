mod support;

use std::path::Path;

use support::{ExampleResult, diarize, file_id_from_path};

fn main() -> ExampleResult<()> {
    support::init_tracing();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 || args.len() > 4 {
        eprintln!("Usage: cargo run --example diarize_wav -- <models-dir> <audio.wav> [file-id]");
        std::process::exit(1);
    }

    let models_dir = Path::new(&args[1]);
    let audio_path = Path::new(&args[2]);
    let file_id = args
        .get(3)
        .cloned()
        .unwrap_or_else(|| file_id_from_path(audio_path));

    let result = diarize(models_dir, audio_path)?;

    print!("{}", result.rttm(&file_id));
    Ok(())
}
