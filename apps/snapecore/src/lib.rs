//! Shared runtime of the SNAPE desktop apps: find the app's own bundled Python (never the user's global one),
//! the SNAPE sources shipped next to it, and the per-user data folders (compiled images, model cache).
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

pub struct Py {
    pub exe: PathBuf,
    pub root: PathBuf, // folder holding compiler/ and spinner/
}

fn bundled_python(dir: &Path) -> PathBuf {
    if cfg!(windows) { dir.join("python.exe") } else { dir.join("bin").join("python3") }
}

/// Bundled layout: <resources>/py (python-build-standalone with numpy, tokenizers) and <resources>/engine (SNAPE sources).
/// Developer fallback: $SNAPE_ROOT (or a parent of the working dir holding compiler/pm_cli.py) and $SNAPE_PYTHON.
pub fn locate(resources: Option<PathBuf>) -> Result<Py, String> {
    if let Some(r) = resources {
        let (exe, root) = (bundled_python(&r.join("py")), r.join("engine"));
        if exe.is_file() && root.join("compiler").is_dir() {
            return Ok(Py { exe, root });
        }
    }
    let ok = |p: &Path| p.join("compiler").join("pm_cli.py").is_file();
    let root = std::env::var_os("SNAPE_ROOT").map(PathBuf::from).filter(|p| ok(p)).or_else(|| {
        let cwd = std::env::current_dir().ok()?;
        cwd.ancestors().find(|p| ok(p)).map(Path::to_path_buf)
    });
    let root = root.ok_or("the bundled Python is missing: reinstall the app (developers: set SNAPE_ROOT)")?;
    let exe = std::env::var_os("SNAPE_PYTHON").map(PathBuf::from).unwrap_or_else(|| (if cfg!(windows) { "python" } else { "python3" }).into());
    Ok(Py { exe, root })
}

/// Per-user folders shared by Potionmaster and Spinner (Spinner opens what Potionmaster compiled).
pub fn data_dir() -> PathBuf {
    dirs::data_local_dir().unwrap_or_else(std::env::temp_dir).join("SNAPE")
}
pub fn images_dir() -> PathBuf { data_dir().join("images") }
pub fn cache_dir() -> PathBuf { data_dir().join("cache") }

impl Py {
    /// `python -I script args`: isolated mode ignores PYTHONPATH, PYTHONHOME and the user site-packages, so only the
    /// app's own interpreter and packages are used.
    pub fn command(&self, script: &str, args: &[String]) -> Command {
        let mut c = Command::new(&self.exe);
        c.arg("-I").arg(self.root.join(script)).args(args).current_dir(&self.root)
            .env("SNAPE_IMAGES", images_dir()).env("SNAPE_CACHE", cache_dir()).env("PYTHONNOUSERSITE", "1")
            .env("PYTHONIOENCODING", "utf-8").env("PYTHONDONTWRITEBYTECODE", "1").env_remove("PYTHONPATH").env_remove("PYTHONHOME")
            .stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
        }
        c
    }

    /// Run a JSON-printing script to the end. Every stdout line goes to `on_line`; the result is the last JSON line,
    /// or Err with its "error" field (or stderr's tail if the script died without printing one).
    pub fn run_json(&self, script: &str, args: &[String], mut on_line: impl FnMut(&str)) -> Result<String, String> {
        let _ = std::fs::create_dir_all(images_dir());
        let mut child: Child = self.command(script, args).spawn().map_err(|e| format!("could not start Python ({}): {e}", self.exe.display()))?;
        let mut last = String::new();
        for line in BufReader::new(child.stdout.take().unwrap()).lines().map_while(Result::ok) {
            on_line(&line);
            if line.trim_start().starts_with('{') { last = line; }
        }
        let mut err = String::new();
        if let Some(mut e) = child.stderr.take() { let _ = std::io::Read::read_to_string(&mut e, &mut err); }
        let status = child.wait().map_err(|e| e.to_string())?;
        if let Ok(serde_json::Value::Object(m)) = serde_json::from_str::<serde_json::Value>(&last) {
            if let Some(e) = m.get("error") { return Err(e.as_str().unwrap_or("error").to_string()); }
        }
        if !status.success() && last.is_empty() {
            let tail: Vec<&str> = err.lines().rev().take(4).collect();
            return Err(format!("Python failed: {}", tail.into_iter().rev().collect::<Vec<_>>().join(" | ")));
        }
        Ok(last)
    }
}

/// Percent-encode for a URL query value.
pub fn urlencode(s: &str) -> String {
    s.bytes().map(|b| match b { b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(), _ => format!("%{b:02X}") }).collect()
}

pub fn urldecode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) { out.push(v); i += 3; continue; }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A compiled image file name the apps may touch: no path parts, the .snp.npz suffix.
pub fn safe_image_name(f: &str) -> bool {
    f.ends_with(".snp.npz") && !f.contains(['/', '\\', ':']) && !f.starts_with('.')
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn url_round_trip() {
        let p = r"D:\data dir\SNAPE\images\Qwen_Qwen3-0.6B_w8_ctx2048.snp.npz";
        assert_eq!(urldecode(&urlencode(p)), p);
        assert_eq!(urldecode("a%2"), "a%2");
    }
    #[test]
    fn image_names() {
        assert!(safe_image_name("Qwen_Qwen3-0.6B_w4_ctx2048.snp.npz"));
        assert!(!safe_image_name("../x.snp.npz") && !safe_image_name("a/b.snp.npz") && !safe_image_name("x.txt"));
    }
}
