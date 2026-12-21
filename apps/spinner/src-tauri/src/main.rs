// Spinner desktop app: the pixel UI in ../ui talks to spinner/sp_cli.py (JSON lines over stdin/stdout), which runs
// in the app's own bundled Python. Potionmaster hands images over with snape-spinner://open?image=<path>.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use serde_json::Value;
use snapecore::{images_dir, locate, urldecode};
use std::io::{BufRead, BufReader, Write};
use std::process::ChildStdin;
use std::sync::Mutex;
use tauri::{Emitter, Manager};
use tauri_plugin_deep_link::DeepLinkExt;
use tauri_plugin_dialog::DialogExt;

struct Backend(Mutex<Option<ChildStdin>>);

/// Image path out of a snape-spinner:// link or a plain .snp.npz path argument.
fn image_arg(a: &str) -> Option<String> {
    if let Some(q) = a.strip_prefix("snape-spinner://open?image=") { return Some(urldecode(q.trim_end_matches('/'))); }
    a.ends_with(".snp.npz").then(|| a.to_string())
}

/// Send one JSON command to the backend, starting it on first use; its stdout lines come back as "sp" events.
#[tauri::command]
fn sp_send(app: tauri::AppHandle, state: tauri::State<Backend>, cmd: Value) -> Result<(), String> {
    let mut guard = state.0.lock().map_err(|e| e.to_string())?;
    if guard.is_none() {
        let py = locate(app.path().resource_dir().ok())?;
        let _ = std::fs::create_dir_all(images_dir());
        let mut c = py.command("spinner/sp_cli.py", &[]);
        c.stdin(std::process::Stdio::piped());
        let mut child = c.spawn().map_err(|e| format!("could not start Python ({}): {e}", py.exe.display()))?;
        *guard = child.stdin.take();
        let (out, err, h) = (child.stdout.take().unwrap(), child.stderr.take().unwrap(), app.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                if let Ok(v) = serde_json::from_str::<Value>(&line) { let _ = h.emit("sp", v); }
            }
            let mut tail = String::new();
            let _ = std::io::Read::read_to_string(&mut BufReader::new(err), &mut tail);
            let last: Vec<&str> = tail.lines().rev().take(3).collect();
            let _ = h.emit("sp", serde_json::json!({ "error": format!("the engine stopped: {}", last.into_iter().rev().collect::<Vec<_>>().join(" | ")) }));
            let _ = child.wait();
            if let Some(s) = h.try_state::<Backend>() { if let Ok(mut g) = s.0.lock() { *g = None; } }
        });
    }
    let stdin = guard.as_mut().unwrap();
    writeln!(stdin, "{cmd}").and_then(|_| stdin.flush()).map_err(|e| { *guard = None; format!("engine pipe closed: {e}") })
}

#[tauri::command]
async fn browse(app: tauri::AppHandle) -> Option<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    app.dialog().file().add_filter("SNAPE image", &["npz"]).set_directory(images_dir()).pick_file(move |f| { let _ = tx.send(f); });
    rx.recv().ok().flatten().map(|f| f.to_string())
}

#[tauri::command]
fn startup_image() -> Option<String> {
    std::env::args().skip(1).find_map(|a| image_arg(&a))
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, argv, _| {   // second launch (a link): hand it to this window
            if let Some(p) = argv.iter().skip(1).find_map(|a| image_arg(a)) { let _ = app.emit("open-image", p); }
            if let Some(w) = app.get_webview_window("main") { let _ = w.set_focus(); }
        }))
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(Backend(Mutex::new(None)))
        .setup(|app| {
            #[cfg(any(windows, target_os = "linux"))]
            let _ = app.deep_link().register_all();
            let h = app.handle().clone();
            app.deep_link().on_open_url(move |e| {
                for u in e.urls() { if let Some(p) = image_arg(u.as_str()) { let _ = h.emit("open-image", p); } }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![sp_send, browse, startup_image])
        .run(tauri::generate_context!())
        .expect("Spinner failed to start");
}
