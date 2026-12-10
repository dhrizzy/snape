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

fn run_cli(python: &str, root: &Path, args: &[String]) -> Result<Value, String> {
    let mut cmd = Command::new(python);
    cmd.arg(root.join("compiler").join("pm_cli.py")).args(args).current_dir(root);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
    }
    let out = cmd.output().map_err(|e| format!("Could not start '{python}': {e}"))?;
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
        let name = hw.split(" (").next().unwrap_or(&hw).to_string();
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

fn show_images(ui: &AppWindow, v: &Value) {
    let rows: Vec<ImageRow> = v.as_array().cloned().unwrap_or_default().iter()
        .map(|i| ImageRow { file: s(i, "file").into(), mb: format!("{} MB", f(i, "mb")).into(), when: s(i, "when").into() })
        .collect();
    ui.set_images(ModelRc::new(VecModel::from(rows)));
}

fn start(ui: &AppWindow, kind: &'static str) {
    let Some(root) = find_root() else {
        ui.set_toast_err(true);
        ui.set_toast("Snape repo not found: set SNAPE_ROOT or run the app from inside the repo.".into());
        return;
    };
    let mut args = vec![kind.to_string()];
    if kind != "images" {
        args.extend([ui.get_model().trim().to_string(), "--fmt".into(), ["w4", "w8", "w16"][ui.get_fmt().clamp(0, 2) as usize].into(),
                     "--ctx".into(), ui.get_ctx().to_string()]);
        if ui.get_kv8() { args.push("--kv8".into()); }
        ui.set_busy(true);
        ui.set_busy_text(if kind == "plan" { "Planning".into() } else { "Compiling".into() });
        if kind == "plan" { ui.set_reveal(0.0); }
    }
    let python = ui.get_python().to_string();
    let weak = ui.as_weak();
    let t0 = Instant::now();
    std::thread::spawn(move || {
        let res = run_cli(&python, &root, &args);
        let _ = weak.upgrade_in_event_loop(move |ui| {
            let secs = t0.elapsed().as_secs_f32();
            if kind != "images" { ui.set_busy(false); }
            match res {
                Ok(v) if kind == "plan" => { show_plan(&ui, &v); toast(&ui, format!("Planned in {secs:.1}s"), false); }
                Ok(v) if kind == "compile" => {
                    toast(&ui, format!("Compiled {} ({} MB) in {secs:.0}s", s(&v, "file"), f(&v, "mb")), false);
                    start(&ui, "images");
                }
                Ok(v) => show_images(&ui, &v),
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
    let ui = AppWindow::new()?;
    ui.set_python(std::env::var("SNAPE_PYTHON").unwrap_or_else(|_| if cfg!(windows) { "python".into() } else { "python3".into() }).into());
    let w = ui.as_weak();
    ui.on_plan(move || if let Some(u) = w.upgrade() { start(&u, "plan") });
    let w = ui.as_weak();
    ui.on_compile(move || if let Some(u) = w.upgrade() { start(&u, "compile") });
    let w = ui.as_weak();
    ui.on_refresh(move || if let Some(u) = w.upgrade() { start(&u, "images") });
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
    start(&ui, "images");
    ui.run()
}
