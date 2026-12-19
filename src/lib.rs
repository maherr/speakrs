/// Keep the returned handle alive until all MIGraphX sessions have been dropped.
#[cfg(unix)]
pub fn preload_migraphx_tf_stub(
    enabled: bool,
) -> Result<Option<libloading::os::unix::Library>, String> {
    use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
    use std::{env, path::PathBuf};

    if !enabled {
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
    unsafe { Library::open(Some(&path), RTLD_NOW | RTLD_GLOBAL) }
        .map(Some)
        .map_err(|err| {
            format!(
                "Error preloading MIGraphX TF stub from {}: {err}",
                path.display()
            )
        })
}

#[cfg(not(unix))]
pub fn preload_migraphx_tf_stub(_enabled: bool) -> Result<Option<()>, String> {
    Ok(None)
}
