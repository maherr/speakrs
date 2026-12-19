use std::process::Command;

#[test]
fn help_and_bad_input_leave_stdout_for_json() {
    for (args, code, prefix) in [
        (&["-h"][..], 0, "Usage:"),
        (&["--mode"], 1, "Missing value after --mode\nUsage:"),
        (&["--gpu", "Cargo.toml"], 1, "Error loading audio:"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_speakrs-cli"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code));
        assert!(output.stdout.is_empty());
        assert!(
            String::from_utf8(output.stderr)
                .unwrap()
                .starts_with(prefix)
        );
    }
}
