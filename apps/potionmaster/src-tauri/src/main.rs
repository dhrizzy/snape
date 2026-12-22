// Potionmaster desktop app: the pixel UI in ../ui drives the potion crate (the Rust compiler) directly.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use serde_json::{json, Value};
use snapecore::{cache_dir, images_dir, init_env, safe_image_name, urlencode};
use tauri::Emitter;
use tauri_plugin_dialog::DialogExt;
use tauri_plugin_opener::OpenerExt;

/// potion with these args (plan / compile / images / fpgas); compile progress goes out as "pm-progress" events.
#[tauri::command]
async fn pm(app: tauri::AppHandle, args: Vec<String>) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || potion::run(&args, &mut |v| { let _ = app.emit("pm-progress", v); }))
        .await.map_err(|e| e.to_string())?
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
fn delete_image(path: String) -> Result<(), String> {
    // shelf folders can be anywhere, so only ever delete a compiled image file by name
    let p = std::path::Path::new(&path);
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !safe_image_name(name) || !p.is_file() { return Err("not an image file".into()); }
    std::fs::remove_file(p).map_err(|e| e.to_string())
}

/// A local checkpoint folder (config.json + *.safetensors + tokenizer.json).
#[tauri::command]
async fn pick_folder(app: tauri::AppHandle) -> Option<String> {
    let (tx, rx) = std::sync::mpsc::channel();
    app.dialog().file().set_title("Checkpoint folder (config.json + safetensors)").pick_folder(move |f| { let _ = tx.send(f); });
    rx.recv().ok().flatten().map(|f| f.to_string())
}

fn main() {
    init_env();
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![pm, paths, open_path, open_spinner, delete_image, pick_folder])
        .run(tauri::generate_context!())
        .expect("Potionmaster failed to start");
}
