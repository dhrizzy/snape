// SNAPE launcher: finds Potionmaster and Spinner in the latest GitHub Release, downloads the installer for this OS,
// installs it per user (no admin), and starts, updates or removes the apps. Offline: install from a local file.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use serde_json::{json, Value};
use snapecore::data_dir;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use tauri::Emitter;
use tauri_plugin_dialog::DialogExt;

const REPO: &str = "dhrizzy/snape";
const APPS: [(&str, &str); 2] = [("Potionmaster", "potionmaster"), ("Spinner", "spinner")]; // product, binary (crate name; only the launcher is renamed)

fn state_file() -> PathBuf { data_dir().join("launcher.json") }
fn state() -> Value { std::fs::read_to_string(state_file()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(json!({})) }
fn save_state(v: &Value) { let _ = std::fs::create_dir_all(data_dir()); let _ = std::fs::write(state_file(), v.to_string()); }
fn binary(product: &str) -> Result<&'static str, String> {
    APPS.iter().find(|a| a.0 == product).map(|a| a.1).ok_or_else(|| format!("unknown app {product}"))
}

/// Where the per-user install of each app lives on this OS.
fn installed_path(product: &str) -> Result<PathBuf, String> {
    let bin = binary(product)?;
    Ok(if cfg!(windows) {
        dirs_local().join(product).join(format!("{bin}.exe"))           // NSIS currentUser default
    } else if cfg!(target_os = "macos") {
        home().join("Applications").join(format!("{product}.app"))
    } else {
        data_dir().join("apps").join(format!("{product}.AppImage"))
    })
}
fn home() -> PathBuf { std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(std::env::temp_dir) }
fn dirs_local() -> PathBuf { std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(std::env::temp_dir) }

/// Installer asset of `product` for this OS and CPU in a release's asset list.
fn pick_asset<'a>(assets: &'a [Value], product: &str) -> Option<&'a Value> {
    let arm = cfg!(target_arch = "aarch64");
    let want: &[&str] = if cfg!(windows) { &["-setup.exe"] } else if cfg!(target_os = "macos") { if arm { &["aarch64.dmg"] } else { &["x64.dmg"] } } else { &[".AppImage"] };
    assets.iter().find(|a| {
        let n = a["name"].as_str().unwrap_or("");
        n.starts_with(&format!("{product}_")) && want.iter().any(|w| n.ends_with(w)) && (cfg!(target_os = "macos") || !n.contains("aarch64") || arm)
    })
}

#[tauri::command]
async fn status() -> Value {
    let st = state();
    let apps: Vec<Value> = APPS.iter().map(|(p, _)| {
        let path = installed_path(p).unwrap();
        json!({ "name": p, "installed": path.exists(), "version": st[p]["version"], "path": path })
    }).collect();
    json!({ "apps": apps, "os": std::env::consts::OS, "arch": std::env::consts::ARCH })
}

/// Latest release (tag, notes, and for each app the asset for this machine).
#[tauri::command]
async fn latest() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let r = ureq::get(&format!("https://api.github.com/repos/{REPO}/releases/latest")).set("User-Agent", "snape-launcher")
            .set("Accept", "application/vnd.github+json").call()
            .map_err(|e| match e { ureq::Error::Status(404, _) => "no public release yet (the repo may still be private): use Install from file".to_string(), e => format!("GitHub: {e}") })?;
        let rel: Value = r.into_json().map_err(|e| e.to_string())?;
        let assets = rel["assets"].as_array().cloned().unwrap_or_default();
        let apps: Vec<Value> = APPS.iter().map(|(p, _)| {
            let a = pick_asset(&assets, p);
            json!({ "name": p, "url": a.map(|a| a["browser_download_url"].clone()), "size": a.map(|a| a["size"].clone()), "file": a.map(|a| a["name"].clone()) })
        }).collect();
        Ok(json!({ "tag": rel["tag_name"], "notes": rel["body"], "apps": apps }))
    }).await.map_err(|e| e.to_string())?
}

fn download(app: &tauri::AppHandle, product: &str, url: &str, file: &str) -> Result<PathBuf, String> {
    if !url.starts_with(&format!("https://github.com/{REPO}/releases/download/")) { return Err("refusing a download from outside the SNAPE releases".into()); }
    let r = ureq::get(url).set("User-Agent", "snape-launcher").call().map_err(|e| format!("download: {e}"))?;
    let total: u64 = r.header("Content-Length").and_then(|s| s.parse().ok()).unwrap_or(0);
    let dir = std::env::temp_dir().join("snape-launcher");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let out = dir.join(Path::new(file).file_name().ok_or("bad file name")?);
    let mut f = std::fs::File::create(&out).map_err(|e| e.to_string())?;
    let (mut rd, mut buf, mut done, mut last) = (r.into_reader(), vec![0u8; 1 << 16], 0u64, 0u64);
    loop {
        let n = rd.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 { break; }
        f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n as u64;
        if done - last > 1 << 20 || done == total { last = done; let _ = app.emit("progress", json!({ "app": product, "done": done, "total": total })); }
    }
    Ok(out)
}

fn run(c: &mut Command) -> Result<(), String> {
    let s = c.status().map_err(|e| e.to_string())?;
    if s.success() { Ok(()) } else { Err(format!("{c:?} failed ({s})")) }
}

/// Install a downloaded (or user-picked) installer file for `product`.
fn install_file(product: &str, file: &Path) -> Result<(), String> {
    let name = file.to_string_lossy().to_string();
    if cfg!(windows) {
        if !name.ends_with(".exe") { return Err("pick the Windows -setup.exe installer".into()); }
        run(Command::new(file).arg("/S"))                      // NSIS silent, per-user: no admin prompt
    } else if cfg!(target_os = "macos") {
        if !name.ends_with(".dmg") { return Err("pick the macOS .dmg".into()); }
        let mnt = std::env::temp_dir().join(format!("snape-{product}-dmg"));
        run(Command::new("hdiutil").args(["attach", "-nobrowse", "-quiet", "-mountpoint"]).arg(&mnt).arg(file))?;
        let dst = installed_path(product)?;
        let _ = std::fs::create_dir_all(dst.parent().unwrap());
        let _ = std::fs::remove_dir_all(&dst);
        let r = run(Command::new("cp").arg("-R").arg(mnt.join(format!("{product}.app"))).arg(&dst));
        let _ = run(Command::new("hdiutil").args(["detach", "-quiet"]).arg(&mnt));
        r
    } else {
        if !name.ends_with(".AppImage") { return Err("pick the Linux .AppImage".into()); }
        let dst = installed_path(product)?;
        std::fs::create_dir_all(dst.parent().unwrap()).map_err(|e| e.to_string())?;
        std::fs::copy(file, &dst).map_err(|e| e.to_string())?;
        run(Command::new("chmod").arg("755").arg(&dst))?;
        let apps = home().join(".local/share/applications");
        let _ = std::fs::create_dir_all(&apps);
        std::fs::write(apps.join(format!("snape-{}.desktop", binary(product)?.to_lowercase())), format!(
            "[Desktop Entry]\nType=Application\nName={product}\nExec=\"{}\" %u\nCategories=Development;\nTerminal=false\n{}",
            dst.display(), if product == "Spinner" { "MimeType=x-scheme-handler/snape-spinner;\n" } else { "" })).map_err(|e| e.to_string())
    }
}

fn remember(product: &str, version: &str) {
    let mut st = state();
    st[product] = json!({ "version": version });
    save_state(&st);
}

#[tauri::command]
async fn install(app: tauri::AppHandle, product: String, url: String, file: String, version: String) -> Result<(), String> {
    binary(&product)?;
    tauri::async_runtime::spawn_blocking(move || {
        let f = download(&app, &product, &url, &file)?;
        let _ = app.emit("progress", json!({ "app": product, "phase": "installing" }));
        install_file(&product, &f)?;
        let _ = std::fs::remove_file(&f);
        remember(&product, &version);
        Ok(())
    }).await.map_err(|e| e.to_string())?
}

#[tauri::command]
async fn install_local(app: tauri::AppHandle, product: String) -> Result<bool, String> {
    binary(&product)?;
    let (tx, rx) = std::sync::mpsc::channel();
    app.dialog().file().set_title(format!("{product} installer")).pick_file(move |f| { let _ = tx.send(f); });
    let Some(f) = rx.recv().ok().flatten() else { return Ok(false) };
    let path = f.into_path().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || { install_file(&product, &path)?; remember(&product, "local"); Ok(true) }).await.map_err(|e| e.to_string())?
}

#[tauri::command]
fn launch(product: String) -> Result<(), String> {
    let p = installed_path(&product)?;
    if !p.exists() { return Err(format!("{product} is not installed")); }
    let r = if cfg!(target_os = "macos") { Command::new("open").arg(&p).spawn() } else { Command::new(&p).spawn() };
    r.map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
async fn uninstall(product: String) -> Result<(), String> {
    let p = installed_path(&product)?;
    tauri::async_runtime::spawn_blocking(move || {
        if cfg!(windows) {
            let un = p.parent().unwrap().join("uninstall.exe");
            if un.exists() { run(Command::new(un).arg("/S"))?; } else { return Err("uninstaller not found".into()); }
        } else if cfg!(target_os = "macos") {
            std::fs::remove_dir_all(&p).map_err(|e| e.to_string())?;
        } else {
            std::fs::remove_file(&p).map_err(|e| e.to_string())?;
            let _ = std::fs::remove_file(home().join(format!(".local/share/applications/snape-{}.desktop", binary(&product)?.to_lowercase())));
        }
        let mut st = state();
        if let Some(o) = st.as_object_mut() { o.remove(&product); }
        save_state(&st);
        Ok(())
    }).await.map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .invoke_handler(tauri::generate_handler![status, latest, install, install_local, launch, uninstall])
        .run(tauri::generate_context!())
        .expect("SNAPE launcher failed to start");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn picks_this_os_asset() {
        let names = ["Potionmaster_1.0.0_x64-setup.exe", "Potionmaster_1.0.0_x64.dmg", "Potionmaster_1.0.0_aarch64.dmg",
                     "Potionmaster_1.0.0_amd64.AppImage", "Spinner_1.0.0_x64-setup.exe", "Spinner_1.0.0_amd64.AppImage", "Spinner_1.0.0_x64.dmg", "Spinner_1.0.0_aarch64.dmg"];
        let assets: Vec<Value> = names.iter().map(|n| json!({ "name": n })).collect();
        let p = pick_asset(&assets, "Potionmaster").unwrap()["name"].as_str().unwrap().to_string();
        let s = pick_asset(&assets, "Spinner").unwrap()["name"].as_str().unwrap().to_string();
        assert!(p.starts_with("Potionmaster_") && s.starts_with("Spinner_"));
        if cfg!(windows) { assert!(p.ends_with("-setup.exe")); }
        if cfg!(target_os = "linux") { assert!(p.ends_with(".AppImage")); }
    }
}
