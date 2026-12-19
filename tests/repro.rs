use std::process::Command;

fn repro(args: &[&str]) -> (i32, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_ort-migraphx-repro"))
        .env_remove("ORT_DYLIB_PATH")
        .env("MIGRAPHX_TF_STUB_PATH", "Cargo.toml")
        .args(args)
        .output()
        .unwrap();
    assert!(output.stdout.is_empty());
    (
        output.status.code().unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn usage_precedes_runtime_initialization() {
    assert_eq!(repro(&["--help"]).0, 0);
    assert!(
        repro(&["--model"])
            .1
            .starts_with("missing value after --model")
    );
    assert!(
        repro(&["a", "b"])
            .1
            .starts_with("expected a single model path")
    );
    assert!(repro(&["--cuda"]).1.starts_with("unknown flag"));
}

#[cfg(unix)]
#[test]
fn only_migraphx_preloads_the_stub_before_ort() {
    for flag in [None, Some("--migraphx"), Some("--gpu")] {
        let mut args = vec!["Cargo.toml"];
        args.extend(flag);
        let (status, error) = repro(&args);
        assert_eq!(status, 1);
        assert!(error.contains("MIGraphX TF stub") && error.contains("Cargo.toml"));
    }
    let (status, error) = repro(&["--gpu", "--cpu", "--model", "Cargo.toml"]);
    assert_eq!(status, 1);
    assert!(error.starts_with("ORT_DYLIB_PATH must point"));
}
