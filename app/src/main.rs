// Potionmaster desktop app (Slint): plan and compile models for Snape. The Python compiler (compiler/pm_cli.py,
// one JSON object per call) runs on a background thread; the UI only redraws while something animates.
#![windows_subsystem = "windows"]

use serde_json::Value;
use slint::{ModelRc, SharedString, Timer, TimerMode, VecModel};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::time::{Duration, Instant};

slint::include_modules!();

fn find_root() -> Option<PathBuf> {
    let ok = |p: &Path| p.join("compiler").join("pm_cli.py").is_file();
    if let Some(p) = std::env::var_os("SNAPE_ROOT").map(PathBuf::from).filter(|p| ok(p)) {
        return Some(p);
    }
    [std::env::current_exe().ok(), std::env::current_dir().ok()]
        .into_iter().flatten().find_map(|s| s.ancestors().find(|p| ok(p)).map(Path::to_path_buf))
}

// The configured Python first; for the default names also the usual alternatives. Store Python is an app alias that
// the PATH search skips, but it starts fine by full path.
fn pythons(configured: &str) -> Vec<String> {
    let mut v = vec![configured.to_string()];
    if configured == "python" || configured == "python3" {
        if cfg!(windows) {
            v.push("py".into());
            if let Some(la) = std::env::var_os("LOCALAPPDATA") {
                let apps = Path::new(&la).join("Microsoft").join("WindowsApps");
                v.extend(["python.exe", "python3.exe"].map(|n| apps.join(n).to_string_lossy().into_owned()));
            }
        } else {
            v.push(if configured == "python" { "python3" } else { "python" }.into());
        }
    }
    v
}

fn run_cli(python: &str, root: &Path, args: &[String]) -> Result<Value, String> {
    let mut out = None;
    for py in pythons(python) {
        let mut cmd = Command::new(&py);
        cmd.arg(root.join("compiler").join("pm_cli.py")).args(args).current_dir(root);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
        }
        match cmd.output() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            r => { out = Some(r.map_err(|e| format!("Could not start '{py}': {e}"))?); break; }
        }
    }
    let out = out.ok_or_else(|| format!("Python not found ('{python}'). Install Python 3 with numpy, torch and transformers, or set its path below."))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().rev().map(str::trim).find(|l| l.starts_with('{') || l.starts_with('['));
    let v: Value = match line {
        Some(l) => serde_json::from_str(l).map_err(|e| format!("Bad JSON from the compiler: {e}"))?,
        None => {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(format!("The compiler gave no result. {}", err.lines().last().unwrap_or("")));
        }
    };
    match v.get("error").and_then(Value::as_str) {
        Some(e) => Err(e.to_string()),
        None => Ok(v),
    }
}

fn s(v: &Value, k: &str) -> String { v.get(k).and_then(Value::as_str).unwrap_or("").to_string() }
fn f(v: &Value, k: &str) -> f64 { v.get(k).and_then(Value::as_f64).unwrap_or(0.0) }

fn show_plan(ui: &AppWindow, p: &Value) {
    let perf = p.get("perf").and_then(Value::as_array).cloned().unwrap_or_default();
    let best = perf.iter().map(|r| f(r, "tok_s")).fold(1.0, f64::max);
    let lmax = best.log10() + 0.3;
    let rows: Vec<PerfRow> = perf.iter().map(|r| {
        let hw = s(r, "hw");
        let mut name = hw.split(" (").next().unwrap_or(&hw).to_string();
        // presets that differ only inside the parentheses keep their last word (chip conservative / aggressive)
        if let Some(tag) = hw.strip_suffix(')').and_then(|h| h.rsplit(", ").next()).filter(|t| t.chars().all(char::is_alphabetic)) {
            name = format!("{name}, {tag}");
        }
        let busy = r.get("busy").and_then(Value::as_object)
            .map(|b| b.iter().map(|(k, v)| format!("{k} {}%", v)).collect::<Vec<_>>().join("   ")).unwrap_or_default();
        PerfRow {
            chip: name.contains("chip"),
            hw: format!("{name}  ·  pos {}", f(r, "pos")).into(),
            toks: f(r, "tok_s") as f32,
            frac: ((f(r, "tok_s").max(1.0).log10() + 0.3) / lmax).clamp(0.03, 1.0) as f32,
            busy: busy.into(),
        }
    }).collect();
    let mut sub = format!("{}  ·  {} layers  ·  hidden {}", s(p, "family"), f(p, "layers"), f(p, "hidden"));
    if f(p, "experts") > 0.0 { sub += &format!("  ·  {} experts", f(p, "experts")); }
    ui.set_title_text(s(p, "model").into());
    ui.set_sub_text(sub.into());
    ui.set_fmt_text(s(p, "fmt").to_uppercase().into());
    ui.set_weight_gb(f(p, "weight_gb") as f32);
    ui.set_instr(f(p, "instr") as f32);
    ui.set_kv_mb(p.get("kv_mb").and_then(Value::as_f64).unwrap_or(-1.0) as f32);
    ui.set_ctx_used(f(p, "ctx") as i32);
    ui.set_best(best as f32);
    ui.set_perf(ModelRc::new(VecModel::from(rows)));
    ui.set_has_plan(true);
    ui.set_reveal(1.0);
}

// build/images listing straight from the filesystem (no Python needed), newest first
fn refresh_images(ui: &AppWindow) {
    let ago = |t: std::time::SystemTime| match t.elapsed().map(|d| d.as_secs()).unwrap_or(0) {
        s @ 0..=59 => format!("{s} s ago"),
        s @ 60..=3599 => format!("{} min ago", s / 60),
        s @ 3600..=86399 => format!("{} h ago", s / 3600),
        s => format!("{} days ago", s / 86400),
    };
    let dir = find_root().map(|r| r.join("build").join("images"));
    let mut v: Vec<_> = dir.and_then(|d| std::fs::read_dir(d).ok()).into_iter().flatten().flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".snp.npz"))
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            let t = m.modified().ok()?;
            Some((t, ImageRow { file: e.file_name().to_string_lossy().into_owned().into(),
                                mb: format!("{:.1} MB", m.len() as f64 / 1e6).into(), when: ago(t).into() }))
        })
        .collect();
    v.sort_by(|a, b| b.0.cmp(&a.0));
    ui.set_images(ModelRc::new(VecModel::from(v.into_iter().map(|x| x.1).collect::<Vec<_>>())));
}

fn start(ui: &AppWindow, kind: &'static str) {
    let Some(root) = find_root() else {
        toast(ui, "Snape repo not found: set SNAPE_ROOT or run the app from inside the repo.".into(), true);
        return;
    };
    let mut args = vec![kind.to_string(), ui.get_model().trim().to_string(), "--fmt".into(),
                        ["w4", "w8", "w16"][ui.get_fmt().clamp(0, 2) as usize].into(), "--ctx".into(), ui.get_ctx().to_string()];
    if ui.get_kv8() { args.push("--kv8".into()); }
    ui.set_busy(true);
    ui.set_busy_text(if kind == "plan" { "Planning".into() } else { "Compiling".into() });
    if kind == "plan" { ui.set_reveal(0.0); }
    let python = ui.get_python().to_string();
    let weak = ui.as_weak();
    let t0 = Instant::now();
    std::thread::spawn(move || {
        let res = run_cli(&python, &root, &args);
        let _ = weak.upgrade_in_event_loop(move |ui| {
            let secs = t0.elapsed().as_secs_f32();
            ui.set_busy(false);
            match res {
                Ok(v) if kind == "plan" => { show_plan(&ui, &v); toast(&ui, format!("Planned in {secs:.1}s"), false); }
                Ok(v) => {
                    toast(&ui, format!("Compiled {} ({} MB) in {secs:.0}s", s(&v, "file"), f(&v, "mb")), false);
                    refresh_images(&ui);
                }
                Err(e) => toast(&ui, e, true),
            }
        });
    });
}

fn toast(ui: &AppWindow, msg: String, err: bool) {
    ui.set_toast_err(err);
    ui.set_toast(msg.into());
    ui.set_toast_on(true);
    let weak = ui.as_weak();
    Timer::single_shot(Duration::from_secs(if err { 12 } else { 6 }), move || {
        if let Some(ui) = weak.upgrade() { ui.set_toast_on(false); }
    });
}

fn main() -> Result<(), slint::PlatformError> {
    if std::env::var_os("SLINT_BACKEND").is_none() {
        // software renderer: ~60 MB vs ~110 MB with the GL one, 0 idle CPU either way; SLINT_BACKEND=winit-femtovg for GPU
        let _ = slint::BackendSelector::new().renderer_name("software".into()).select();
    }
    let ui = AppWindow::new()?;
    ui.set_python(std::env::var("SNAPE_PYTHON").unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() }).into());
    let w = ui.as_weak();
    ui.on_plan(move || if let Some(u) = w.upgrade() { start(&u, "plan") });
    let w = ui.as_weak();
    ui.on_compile(move || if let Some(u) = w.upgrade() { start(&u, "compile") });
    let w = ui.as_weak();
    ui.on_refresh(move || if let Some(u) = w.upgrade() { refresh_images(&u) });
    // elapsed-time label while a job runs (ticks 5x/s only while busy)
    let ticker = Rc::new(Timer::default());
    let (w, began) = (ui.as_weak(), Rc::new(std::cell::Cell::new(None::<Instant>)));
    ticker.start(TimerMode::Repeated, Duration::from_millis(200), move || {
        let Some(ui) = w.upgrade() else { return };
        if ui.get_busy() {
            let t = began.get().unwrap_or_else(Instant::now);
            began.set(Some(t));
            ui.set_elapsed(SharedString::from(format!("{:.0}s", t.elapsed().as_secs_f32())));
        } else {
            began.set(None);
        }
    });
    refresh_images(&ui);
    ui.run()
}
