// Spinner desktop app: the pixel UI in ../ui talks to the spin crate (the Rust engine: bit-exact reference machine)
// on a worker thread. Potionmaster hands images over with snape-spinner://open?image=<path>.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use serde_json::Value;
use snapecore::{images_dir, init_env, urldecode};
use std::sync::mpsc::Sender;
use std::sync::Mutex;
use tauri::{Emitter, Manager};
use tauri_plugin_deep_link::DeepLinkExt;
use tauri_plugin_dialog::DialogExt;

struct Backend(Mutex<Option<Sender<Value>>>);

/// Image path out of a snape-spinner:// link or a plain .snp.npz path argument.
fn image_arg(a: &str) -> Option<String> {
    if let Some(q) = a.strip_prefix("snape-spinner://open?image=") { return Some(urldecode(q.trim_end_matches('/'))); }
    a.ends_with(".snp.npz").then(|| a.to_string())
}

/// Send one JSON command to the engine (started on first use, one worker thread); events come back as "sp".
#[tauri::command]
fn sp_send(app: tauri::AppHandle, state: tauri::State<Backend>, cmd: Value) -> Result<(), String> {
    let mut guard = state.0.lock().map_err(|e| e.to_string())?;
    if guard.is_none() {
        let (tx, rx) = std::sync::mpsc::channel::<Value>();
        let h = app.clone();
        std::thread::spawn(move || {
            let mut eng = spin::Engine { session: None, images_dir: images_dir() };
            for c in rx { eng.handle(&c, &mut |v| { let _ = h.emit("sp", v); }); }
        });
        *guard = Some(tx);
    }
    guard.as_ref().unwrap().send(cmd).map_err(|e| format!("engine stopped: {e}"))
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
    init_env();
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
