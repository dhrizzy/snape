// Potionmaster desktop app: the pixel UI in ../ui drives compiler/pm_cli.py in the app's own bundled Python.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use serde_json::{json, Value};
use snapecore::{images_dir, cache_dir, locate, safe_image_name, urlencode};
use tauri::{Emitter, Manager};
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

/// pm_cli with these args; {"progress": ...} lines are forwarded as "pm-progress" events while it runs.
#[tauri::command]
async fn pm(app: tauri::AppHandle, args: Vec<String>) -> Result<Value, String> {
    let py = locate(app.path().resource_dir().ok())?;
    tauri::async_runtime::spawn_blocking(move || {
        let out = py.run_json("compiler/pm_cli.py", &args, |line| {
            if line.starts_with("{\"progress\"") {
                if let Ok(v) = serde_json::from_str::<Value>(line) { let _ = app.emit("pm-progress", v); }
            }
        })?;
        serde_json::from_str(&out).map_err(|e| format!("bad reply from the compiler: {e}"))
    }).await.map_err(|e| e.to_string())?
}

#[tauri::command]
fn paths() -> Value {
    let _ = std::fs::create_dir_all(images_dir());
    json!({ "images": images_dir(), "cache": cache_dir() })
}

#[tauri::command]
fn open_path(app: tauri::AppHandle, path: String) -> Result<(), String> {
    app.opener().open_path(path, None::<&str>).map_err(|e| e.to_string())
}

/// Hand an image to Spinner through its snape-spinner:// link (registered by the Spinner installer).
#[tauri::command]
fn open_spinner(app: tauri::AppHandle, image: String) -> Result<(), String> {
    app.opener().open_url(format!("snape-spinner://open?image={}", urlencode(&image)), None::<&str>)
        .map_err(|_| "Spinner is not installed: get it from the SNAPE launcher".to_string())
}

#[tauri::command]
fn delete_image(file: String) -> Result<(), String> {
    if !safe_image_name(&file) { return Err("not an image file name".into()); }
    std::fs::remove_file(images_dir().join(file)).map_err(|e| e.to_string())
}

/// A local checkpoint folder (config.json + *.safetensors + tokenizer.json).
#[tauri::command]
async fn pick_folder(app: tauri::AppHandle) -> Option<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    app.dialog().file().set_title("Checkpoint folder (config.json + safetensors)").pick_folder(move |f| { let _ = tx.send(f); });
    rx.recv().ok().flatten().map(|f| f.to_string())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![pm, paths, open_path, open_spinner, delete_image, pick_folder])
        .run(tauri::generate_context!())
        .expect("Potionmaster failed to start");
}
