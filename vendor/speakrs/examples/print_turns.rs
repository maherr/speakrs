mod support;

use std::path::Path;

use support::{ExampleResult, diarize};

fn main() -> ExampleResult<()> {
    support::init_tracing();
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: cargo run --example print_turns -- <models-dir> <audio.wav>");
        std::process::exit(1);
    }

    let models_dir = Path::new(&args[1]);
    let audio_path = Path::new(&args[2]);

    let result = diarize(models_dir, audio_path)?;

    println!("start\tend\tspeaker");
    for segment in result.segments {
        println!(
            "{:.3}\t{:.3}\t{}",
            segment.start, segment.end, segment.speaker
        );
    }

    Ok(())
}
